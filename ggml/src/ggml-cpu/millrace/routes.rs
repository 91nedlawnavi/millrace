// Qwen4 host routing for up to eight verification tokens.
use std::slice;

const LIMIT: usize = 8 * 8;
const EMPTY: u8 = u8::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Job {
    expert: u8,
    first: u8,
    second: u8,
}

const _: () = assert!(std::mem::size_of::<Job>() == 3);

// A pair shares an unpack of the weights. A third occurrence starts a new job.
fn group(ids: &[i32], jobs: &mut [Job; LIMIT]) -> Option<usize> {
    if ids.is_empty() || ids.len() > LIMIT || ids.len() % 8 != 0 {
        return None;
    }
    let mut open = [EMPTY; 256];
    let mut count = 0;
    for (slot, &id) in ids.iter().enumerate() {
        if id == -1 {
            continue;
        }
        let expert = u8::try_from(id).ok()?;
        let index = &mut open[expert as usize];
        if *index == EMPTY {
            jobs[count] = Job {
                expert,
                first: slot as u8,
                second: EMPTY,
            };
            *index = count as u8;
            count += 1;
        } else {
            jobs[*index as usize].second = slot as u8;
            *index = EMPTY;
        }
    }
    Some(count)
}

/// Returns the job count, or -1 on invalid input.
///
/// # Safety
/// The caller supplies count aligned i32 IDs and separate space for 64 jobs.
/// Only the returned prefix of the output is initialized.
#[no_mangle]
pub unsafe extern "C" fn millrace_group_routes(
    ids: *const i32,
    count: usize,
    out: *mut Job,
) -> i32 {
    if ids.is_null() || out.is_null() || count > LIMIT {
        return -1;
    }
    let ids = unsafe { slice::from_raw_parts(ids, count) };
    let mut jobs = [Job {
        expert: 0,
        first: EMPTY,
        second: EMPTY,
    }; LIMIT];
    match group(ids, &mut jobs) {
        Some(n) => {
            unsafe { std::ptr::copy_nonoverlapping(jobs.as_ptr(), out, n) };
            n as i32
        }
        None => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify(ids: &[i32]) {
        let mut jobs = [Job {
            expert: 0,
            first: 0,
            second: 0,
        }; LIMIT];
        let n = unsafe { millrace_group_routes(ids.as_ptr(), ids.len(), jobs.as_mut_ptr()) };
        let mut counts = [0usize; 256];
        for &id in ids.iter().filter(|&&id| id != -1) {
            counts[id as usize] += 1;
        }
        assert_eq!(
            n as usize,
            counts.iter().map(|&k| (k + 1) / 2).sum::<usize>()
        );
        let mut rebuilt = vec![-1; ids.len()];
        for j in &jobs[..n as usize] {
            assert!(j.first < j.second);
            for slot in [j.first, j.second] {
                if slot != EMPTY {
                    assert_eq!(rebuilt[slot as usize], -1);
                    rebuilt[slot as usize] = i32::from(j.expert);
                }
            }
        }
        assert_eq!(ids, rebuilt);
    }

    #[test]
    fn extremes() {
        verify(&[-1; 64]);
        verify(&[255; 64]);
        verify(&(0..64).collect::<Vec<_>>());
    }

    #[test]
    fn sparse_and_shared() {
        let mut seed = 1234u32;
        for n in 1..=8 {
            for _ in 0..500 {
                let ids: Vec<i32> = (0..8 * n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 24) % 23) as i32 - 1
                    })
                    .collect();
                verify(&ids);
            }
        }
    }

    #[test]
    fn invalid_ids_and_lengths() {
        let mut jobs = [Job {
            expert: 0,
            first: 0,
            second: 0,
        }; LIMIT];
        for ids in [&[][..], &[-2; 8], &[256; 8], &[0; 7], &[0; 72]] {
            assert_eq!(
                unsafe { millrace_group_routes(ids.as_ptr(), ids.len(), jobs.as_mut_ptr()) },
                -1
            );
        }
    }
}
