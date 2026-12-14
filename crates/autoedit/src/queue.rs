//! The job manager: a persistent queue of photos to edit, with each photo's state.
//!
//! The queue is plain JSON the caller saves after every change, so a run that is stopped (closed
//! terminal, crash, power cut) picks up where it left off: photos that were mid-edit go back to
//! pending, finished ones are not redone, and a photo whose file changed since it was edited is
//! queued again.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Version of the saved queue format.
pub const QUEUE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum JobState {
    Pending,
    Processing,
    Completed,
    Failed,
}

/// What identifies a version of an input file: its size and modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Signature {
    pub size: u64,
    pub modified_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    pub id: u64,
    /// The input photo's path.
    pub input: String,
    /// Its folder relative to the input root ("" at the top), kept in the output.
    pub rel_dir: String,
    pub signature: Signature,
    pub state: JobState,
    pub attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The detected scene and the settings applied, for the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applied: Option<Value>,
    /// Warnings the engine reported for this photo.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Seconds since the Unix epoch of the last state change.
    pub updated: u64,
}

/// How many jobs are in each state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Counts {
    pub pending: usize,
    pub processing: usize,
    pub completed: usize,
    pub failed: usize,
}

impl Counts {
    pub fn total(&self) -> usize {
        self.pending + self.processing + self.completed + self.failed
    }
}

/// What [`JobQueue::add`] did with an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Added {
    New,
    /// The file changed since it was edited or failed: queued again.
    Requeued,
    /// Already queued or done with this version of the file.
    Unchanged,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobQueue {
    pub version: u32,
    pub next_id: u64,
    pub jobs: Vec<Job>,
}

impl Default for JobQueue {
    fn default() -> Self {
        JobQueue { version: QUEUE_VERSION, next_id: 1, jobs: Vec::new() }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum QueueError {
    #[error("the job queue is not valid: {0}")]
    Invalid(String),
    #[error("the job queue was written by a newer version (format {0}); update PhotoCraft")]
    Newer(u32),
}

impl JobQueue {
    pub fn from_json(text: &str) -> Result<JobQueue, QueueError> {
        let q: JobQueue = serde_json::from_str(text).map_err(|e| QueueError::Invalid(e.to_string()))?;
        if q.version > QUEUE_VERSION {
            return Err(QueueError::Newer(q.version));
        }
        Ok(q)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".into())
    }

    /// Jobs left in Processing by a run that stopped go back to Pending.
    pub fn recover(&mut self, now: u64) -> usize {
        let mut n = 0;
        for job in self.jobs.iter_mut().filter(|j| j.state == JobState::Processing) {
            job.state = JobState::Pending;
            job.updated = now;
            n += 1;
        }
        n
    }

    /// Queues an input unless this version of it is already queued or done.
    pub fn add(&mut self, input: &str, rel_dir: &str, signature: Signature, now: u64) -> Added {
        if let Some(job) = self.jobs.iter_mut().find(|j| j.input == input) {
            if job.signature == signature {
                return Added::Unchanged;
            }
            job.signature = signature;
            job.rel_dir = rel_dir.to_owned();
            if job.state != JobState::Pending {
                job.state = JobState::Pending;
                job.attempts = 0;
                job.error = None;
                job.updated = now;
                return Added::Requeued;
            }
            return Added::Unchanged;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.jobs.push(Job {
            id,
            input: input.to_owned(),
            rel_dir: rel_dir.to_owned(),
            signature,
            state: JobState::Pending,
            attempts: 0,
            output: None,
            error: None,
            scene: None,
            applied: None,
            warnings: Vec::new(),
            updated: now,
        });
        Added::New
    }

    /// Failed jobs with fewer than `max_attempts` tries go back to Pending.
    pub fn retry_failed(&mut self, max_attempts: u32, now: u64) -> usize {
        let mut n = 0;
        for job in self.jobs.iter_mut().filter(|j| j.state == JobState::Failed && j.attempts < max_attempts) {
            job.state = JobState::Pending;
            job.updated = now;
            n += 1;
        }
        n
    }

    /// Takes the oldest pending job, marking it Processing. Returns a copy for the worker.
    pub fn claim(&mut self, now: u64) -> Option<Job> {
        let job = self.jobs.iter_mut().find(|j| j.state == JobState::Pending)?;
        job.state = JobState::Processing;
        job.attempts += 1;
        job.updated = now;
        Some(job.clone())
    }

    fn get_mut(&mut self, id: u64) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    pub fn complete(&mut self, id: u64, output: String, scene: String, applied: Value, warnings: Vec<String>, now: u64) {
        if let Some(job) = self.get_mut(id) {
            job.state = JobState::Completed;
            job.output = Some(output);
            job.error = None;
            job.scene = Some(scene);
            job.applied = Some(applied);
            job.warnings = warnings;
            job.updated = now;
        }
    }

    pub fn fail(&mut self, id: u64, error: String, now: u64) {
        if let Some(job) = self.get_mut(id) {
            job.state = JobState::Failed;
            job.error = Some(error);
            job.updated = now;
        }
    }

    pub fn counts(&self) -> Counts {
        let mut c = Counts::default();
        for job in &self.jobs {
            match job.state {
                JobState::Pending => c.pending += 1,
                JobState::Processing => c.processing += 1,
                JobState::Completed => c.completed += 1,
                JobState::Failed => c.failed += 1,
            }
        }
        c
    }
}

/// Seconds since the Unix epoch now (0 if the clock is before it).
pub fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(size: u64) -> Signature {
        Signature { size, modified_secs: 1 }
    }

    #[test]
    fn a_stopped_run_resumes_without_redoing_finished_photos() {
        let mut q = JobQueue::default();
        q.add("a.jpg", "", sig(1), 0);
        q.add("b.jpg", "", sig(1), 0);
        q.add("c.jpg", "", sig(1), 0);
        let a = q.claim(1).unwrap();
        q.complete(a.id, "out/a.jpg".into(), "general".into(), Value::Null, Vec::new(), 2);
        let _b = q.claim(3).unwrap(); // stopped mid-edit
        let saved = q.to_json();

        let mut q = JobQueue::from_json(&saved).unwrap();
        assert_eq!(q.recover(4), 1);
        let next: Vec<String> = std::iter::from_fn(|| q.claim(5).map(|j| j.input)).collect();
        assert_eq!(next, ["b.jpg", "c.jpg"]);
        assert_eq!(q.counts().completed, 1);
    }

    #[test]
    fn a_changed_file_is_queued_again_and_an_unchanged_one_is_not() {
        let mut q = JobQueue::default();
        assert_eq!(q.add("a.jpg", "", sig(1), 0), Added::New);
        let a = q.claim(0).unwrap();
        q.complete(a.id, "o".into(), "general".into(), Value::Null, Vec::new(), 0);
        assert_eq!(q.add("a.jpg", "", sig(1), 0), Added::Unchanged);
        assert_eq!(q.add("a.jpg", "", sig(2), 0), Added::Requeued);
        assert_eq!(q.counts().pending, 1);
    }

    #[test]
    fn failed_jobs_retry_only_up_to_the_limit() {
        let mut q = JobQueue::default();
        q.add("a.jpg", "", sig(1), 0);
        for _ in 0..3 {
            let j = q.claim(0).unwrap();
            q.fail(j.id, "boom".into(), 0);
            q.retry_failed(3, 0);
        }
        assert_eq!(q.counts().failed, 1, "three attempts used, no more retries");
        assert!(q.claim(0).is_none());
    }

    #[test]
    fn a_queue_from_a_newer_version_is_refused() {
        let text = r#"{"version": 99, "nextId": 1, "jobs": []}"#;
        assert!(matches!(JobQueue::from_json(text), Err(QueueError::Newer(99))));
    }
}
