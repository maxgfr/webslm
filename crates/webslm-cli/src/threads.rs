//! How many CPU threads to run on.
//!
//! In a container the host's core count is the wrong answer: a pod limited
//! to 2 CPUs on a 64-core host gets throttled if 64 threads compete for
//! its quota. The default is the smaller of
//! [`std::thread::available_parallelism`] (cores, and the CPU affinity
//! mask) and the cgroup CPU quota, rounded down (at least 1):
//!
//! - cgroup v2: `cpu.max` (`<quota> <period>`, or `max <period>` when
//!   unlimited) of the process's cgroup (from `/proc/self/cgroup`, line
//!   `0::<path>`) and of every parent up to the root;
//! - cgroup v1: `cpu.cfs_quota_us` / `cpu.cfs_period_us` of the `cpu`
//!   controller's hierarchy (`-1` when unlimited).
//!
//! Inside a container the cgroup path from `/proc/self/cgroup` usually
//! does not exist under the mount point (the container sees its own cgroup
//! as the root), so the mount root is read as well.
//!
//! `--threads N` or `WEBSLM_THREADS` override the default.

use std::path::{Path, PathBuf};

/// The thread count to use and why.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadChoice {
    /// Threads the CPU kernels split work across.
    pub threads: usize,
    /// Where the count comes from, for the startup line.
    pub reason: String,
}

/// A CPU limit from the cgroup hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuQuota {
    /// CPUs the quota allows (quota / period), e.g. 1.5.
    pub cpus: f64,
    /// The file it was read from.
    pub file: PathBuf,
}

/// Picks the thread count: `requested` when given, else the available
/// cores capped by the cgroup quota.
pub fn choose(requested: Option<usize>) -> ThreadChoice {
    if let Some(n) = requested {
        return ThreadChoice {
            threads: n.max(1),
            reason: "--threads / WEBSLM_THREADS".to_owned(),
        };
    }
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    from_quota(cores, cgroup_quota(Path::new("/")))
}

/// Combines the core count and the quota (see the module docs).
pub fn from_quota(cores: usize, quota: Option<CpuQuota>) -> ThreadChoice {
    match quota {
        Some(q) if (q.cpus.floor() as usize).max(1) < cores => ThreadChoice {
            threads: (q.cpus.floor() as usize).max(1),
            reason: format!("cgroup CPU quota of {} CPUs ({})", q.cpus, q.file.display()),
        },
        _ => ThreadChoice {
            threads: cores.max(1),
            reason: "available cores".to_owned(),
        },
    }
}

/// The tightest CPU quota of the current process's cgroups, reading the
/// files under `root` (`/` in production, a fake tree in tests).
pub fn cgroup_quota(root: &Path) -> Option<CpuQuota> {
    let cgroups = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    let mount = root.join("sys/fs/cgroup");
    let mut best: Option<CpuQuota> = None;
    let mut consider = |quota: Option<CpuQuota>| {
        if let Some(q) = quota
            && best.as_ref().is_none_or(|b| q.cpus < b.cpus)
        {
            best = Some(q);
        }
    };
    for line in cgroups.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(_id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let path = path.trim_start_matches('/');
        if controllers.is_empty() {
            // cgroup v2: the unified hierarchy.
            for dir in ancestors(&mount, path) {
                consider(read_v2(&dir.join("cpu.max")));
            }
        } else if controllers.split(',').any(|c| c == "cpu") {
            // cgroup v1: the `cpu` controller, mounted alone or with
            // `cpuacct`.
            for name in ["cpu,cpuacct", "cpuacct,cpu", "cpu"] {
                let base = mount.join(name);
                if base.is_dir() {
                    for dir in ancestors(&base, path) {
                        consider(read_v1(&dir));
                    }
                    break;
                }
            }
        }
    }
    best
}

/// `base/path` and each of its parents up to `base`, deepest first.
fn ancestors(base: &Path, path: &str) -> Vec<PathBuf> {
    let mut dirs = vec![base.to_path_buf()];
    let mut current = base.to_path_buf();
    for part in path.split('/').filter(|p| !p.is_empty() && *p != "..") {
        current = current.join(part);
        dirs.push(current.clone());
    }
    dirs.reverse();
    dirs
}

/// `cpu.max`: `<quota> <period>` or `max <period>`.
fn read_v2(file: &Path) -> Option<CpuQuota> {
    let text = std::fs::read_to_string(file).ok()?;
    let mut fields = text.split_whitespace();
    let quota: f64 = fields.next()?.parse().ok()?; // `max` fails here
    let period: f64 = fields.next().map_or(Some(100_000.0), |p| p.parse().ok())?;
    quota_of(quota, period, file)
}

/// `cpu.cfs_quota_us` and `cpu.cfs_period_us`; a quota of -1 is unlimited.
fn read_v1(dir: &Path) -> Option<CpuQuota> {
    let file = dir.join("cpu.cfs_quota_us");
    let quota: f64 = std::fs::read_to_string(&file).ok()?.trim().parse().ok()?;
    let period: f64 = std::fs::read_to_string(dir.join("cpu.cfs_period_us"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    quota_of(quota, period, &file)
}

fn quota_of(quota: f64, period: f64, file: &Path) -> Option<CpuQuota> {
    (quota > 0.0 && period > 0.0).then(|| CpuQuota {
        cpus: quota / period,
        file: file.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake filesystem root with `files` (relative path, content).
    fn fake_root(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("webslm-cgroup-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (path, content) in files {
            let file = root.join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, content).unwrap();
        }
        root
    }

    #[test]
    fn reads_cgroup_v2_quotas() {
        // A container: its cgroup is the mount root.
        let root = fake_root(
            "v2",
            &[
                ("proc/self/cgroup", "0::/\n"),
                ("sys/fs/cgroup/cpu.max", "200000 100000\n"),
            ],
        );
        let quota = cgroup_quota(&root).unwrap();
        assert_eq!(quota.cpus, 2.0);
        assert_eq!(from_quota(16, Some(quota.clone())).threads, 2);
        assert!(from_quota(16, Some(quota)).reason.contains("2 CPUs"));
        // Fewer cores than the quota: the cores win.
        assert_eq!(from_quota(1, cgroup_quota(&root)).threads, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nested_cgroup_v2_takes_the_tightest_limit() {
        let root = fake_root(
            "v2-nested",
            &[
                ("proc/self/cgroup", "0::/kubepods/pod1/app\n"),
                ("sys/fs/cgroup/cpu.max", "max 100000\n"),
                ("sys/fs/cgroup/kubepods/cpu.max", "800000 100000\n"),
                ("sys/fs/cgroup/kubepods/pod1/cpu.max", "150000 100000\n"),
                ("sys/fs/cgroup/kubepods/pod1/app/cpu.max", "max 100000\n"),
            ],
        );
        let quota = cgroup_quota(&root).unwrap();
        assert_eq!(quota.cpus, 1.5);
        assert!(quota.file.ends_with("kubepods/pod1/cpu.max"));
        // Rounded down, at least one.
        assert_eq!(from_quota(8, Some(quota)).threads, 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unlimited_cgroups_have_no_quota() {
        let root = fake_root(
            "v2-max",
            &[
                ("proc/self/cgroup", "0::/user.slice\n"),
                ("sys/fs/cgroup/cpu.max", "max 100000\n"),
                ("sys/fs/cgroup/user.slice/cpu.max", "max 100000\n"),
            ],
        );
        assert_eq!(cgroup_quota(&root), None);
        assert_eq!(from_quota(4, None).threads, 4);
        let _ = std::fs::remove_dir_all(&root);
        // No cgroup files at all (macOS, Windows).
        assert_eq!(cgroup_quota(Path::new("/nonexistent-webslm-root")), None);
    }

    #[test]
    fn reads_cgroup_v1_quotas() {
        let root = fake_root(
            "v1",
            &[
                (
                    "proc/self/cgroup",
                    "12:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n",
                ),
                // Inside the container the path does not exist: the mount
                // root holds the container's own limit.
                ("sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "300000\n"),
                ("sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n"),
            ],
        );
        let quota = cgroup_quota(&root).unwrap();
        assert_eq!(quota.cpus, 3.0);
        assert_eq!(from_quota(32, Some(quota)).threads, 3);
        let _ = std::fs::remove_dir_all(&root);

        let unlimited = fake_root(
            "v1-unlimited",
            &[
                ("proc/self/cgroup", "4:cpu,cpuacct:/\n"),
                ("sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "-1\n"),
                ("sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n"),
            ],
        );
        assert_eq!(cgroup_quota(&unlimited), None);
        let _ = std::fs::remove_dir_all(&unlimited);
    }

    #[test]
    fn explicit_counts_win() {
        let choice = choose(Some(3));
        assert_eq!(choice.threads, 3);
        assert!(choose(None).threads >= 1);
    }
}
