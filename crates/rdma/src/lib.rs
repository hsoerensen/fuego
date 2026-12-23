//! One-sided libibverbs RoCEv2 dual-rail transport + multi-rank (TP1/TP2/TP3/TP4)
//! Switch 1-Hop Direct, Recursive Doubling, and Star/Ring collectives.
//! Supports zero-copy UMA GPU registration on NVIDIA GB10 (DGX Spark).

use std::ffi::{c_char, c_void, CString};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    Switch,
    DirectRing,
    K4Mesh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveAlgo {
    SwitchOneHopDirect,
    SwitchRecursiveDoubling,
    RingTwoHopBidir,
    RingBandwidthOptimal,
}

/// Select the fastest collective algorithm for a given topology, world size, and tensor byte size.
pub fn select_allreduce_algo(
    topo: Topology,
    world_size: usize,
    bytes: usize,
    optimize_p99: bool,
) -> CollectiveAlgo {
    match topo {
        Topology::Switch | Topology::K4Mesh => {
            if bytes <= 45 * 1024 {
                CollectiveAlgo::SwitchOneHopDirect
            } else if bytes <= 120 * 1024 || (optimize_p99 && bytes <= 192 * 1024) {
                if optimize_p99 && world_size <= 4 {
                    CollectiveAlgo::SwitchOneHopDirect
                } else {
                    CollectiveAlgo::SwitchRecursiveDoubling
                }
            } else {
                CollectiveAlgo::RingBandwidthOptimal
            }
        }
        Topology::DirectRing => {
            if world_size == 4 && bytes <= 24 * 1024 {
                CollectiveAlgo::RingTwoHopBidir
            } else {
                CollectiveAlgo::RingBandwidthOptimal
            }
        }
    }
}

#[repr(C)]
pub struct SparkRdmaPeerRaw {
    _private: [u8; 0],
}

extern "C" {
    fn fuego_rdma_peer_connect(
        is_server: i32,
        addr_ip: *const c_char,
        port: i32,
        n_rails: i32,
        dev0: *const c_char,
        gid0: i32,
        dev1: *const c_char,
        gid1: i32,
        max_payload_bytes: usize,
    ) -> *mut SparkRdmaPeerRaw;
    fn fuego_rdma_peer_tx_base(p: *mut SparkRdmaPeerRaw) -> *mut c_void;
    fn fuego_rdma_peer_rx_base(p: *mut SparkRdmaPeerRaw) -> *mut c_void;
    fn fuego_rdma_peer_total_bytes(p: *mut SparkRdmaPeerRaw) -> usize;
    fn fuego_rdma_peer_tx_slot(p: *mut SparkRdmaPeerRaw, slot: i32) -> *mut c_void;
    fn fuego_rdma_peer_rx_slot(p: *mut SparkRdmaPeerRaw, slot: i32) -> *mut c_void;
    fn fuego_rdma_peer_write(p: *mut SparkRdmaPeerRaw, slot: i32, payload_bytes: usize, seq: u64) -> i32;
    fn fuego_rdma_peer_wait(p: *mut SparkRdmaPeerRaw, slot: i32, payload_bytes: usize, seq: u64);
    fn fuego_rdma_peer_poll(p: *mut SparkRdmaPeerRaw, slot: i32, expect_striped: i32, seq: u64) -> i32;
    fn fuego_rdma_peer_destroy(p: *mut SparkRdmaPeerRaw);
}

/// Owned dual-rail (up to 196 Gbps) one-sided RoCEv2 RDMA peer link.
pub struct RdmaPeer {
    raw: *mut SparkRdmaPeerRaw,
    pub seq: u64,
    pub max_payload: usize,
}

unsafe impl Send for RdmaPeer {}
unsafe impl Sync for RdmaPeer {}

impl RdmaPeer {
    pub fn connect(
        is_server: bool,
        addr_ip: &str,
        port: u16,
        dev0: &str,
        gid0: i32,
        dev1: Option<(&str, i32)>,
        max_payload_bytes: usize,
    ) -> Result<Self, String> {
        let c_ip = CString::new(addr_ip).map_err(|e| e.to_string())?;
        let c_d0 = CString::new(dev0).map_err(|e| e.to_string())?;
        let (n_rails, c_d1, g1) = match dev1 {
            Some((d, g)) => (2, CString::new(d).map_err(|e| e.to_string())?, g),
            None => (1, CString::new("").unwrap(), 0),
        };
        let raw = unsafe {
            fuego_rdma_peer_connect(
                if is_server { 1 } else { 0 },
                c_ip.as_ptr(),
                port as i32,
                n_rails,
                c_d0.as_ptr(),
                gid0,
                c_d1.as_ptr(),
                g1,
                max_payload_bytes,
            )
        };
        if raw.is_null() {
            return Err(format!(
                "RDMA peer connect failed (server={}, ip={}:{}, dev0={})",
                is_server, addr_ip, port, dev0
            ));
        }
        Ok(Self {
            raw,
            seq: 1,
            max_payload: max_payload_bytes,
        })
    }

    pub fn tx_base(&self) -> (*mut c_void, usize) {
        unsafe { (fuego_rdma_peer_tx_base(self.raw), fuego_rdma_peer_total_bytes(self.raw)) }
    }

    pub fn rx_base(&self) -> (*mut c_void, usize) {
        unsafe { (fuego_rdma_peer_rx_base(self.raw), fuego_rdma_peer_total_bytes(self.raw)) }
    }

    #[inline]
    pub fn tx_slot(&self, slot: usize) -> *mut c_void {
        unsafe { fuego_rdma_peer_tx_slot(self.raw, slot as i32) }
    }

    #[inline]
    pub fn rx_slot(&self, slot: usize) -> *mut c_void {
        unsafe { fuego_rdma_peer_rx_slot(self.raw, slot as i32) }
    }

    #[inline]
    pub fn exchange_slot(&mut self, slot: usize, payload_bytes: usize) {
        let s = self.seq;
        self.seq += 1;
        let rc = unsafe { fuego_rdma_peer_write(self.raw, slot as i32, payload_bytes, s) };
        assert_eq!(rc, 0, "RDMA write failed rc={}", rc);
        unsafe { fuego_rdma_peer_wait(self.raw, slot as i32, payload_bytes, s) };
    }

    #[inline]
    pub fn write_slot(&self, slot: usize, payload_bytes: usize, seq: u64) {
        let rc = unsafe { fuego_rdma_peer_write(self.raw, slot as i32, payload_bytes, seq) };
        assert_eq!(rc, 0, "RDMA write failed rc={}", rc);
    }

    #[inline]
    pub fn wait_slot(&self, slot: usize, payload_bytes: usize, seq: u64) {
        unsafe { fuego_rdma_peer_wait(self.raw, slot as i32, payload_bytes, seq) };
    }

    #[inline]
    pub fn poll_slot(&self, slot: usize, expect_striped: bool, seq: u64) -> bool {
        unsafe { fuego_rdma_peer_poll(self.raw, slot as i32, if expect_striped { 1 } else { 0 }, seq) != 0 }
    }
}

impl Drop for RdmaPeer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { fuego_rdma_peer_destroy(self.raw) };
        }
    }
}

/// Multi-rank RDMA collective group (world_size = 2, 3, or 4) supporting:
/// - Full-mesh Switch 1-Hop Direct AllReduce (CRS812 switch, world_size = 2..4)
/// - Power-of-2 Recursive Doubling AllReduce (CRS812 switch, world_size = 4, 45..120 KB)
/// - Hub/Star 2-Step AllReduce (for 3-node daisy-chain topologies like rank1 <-> rank0 <-> rank2!)
pub struct RdmaGroup {
    pub rank: usize,
    pub world_size: usize,
    pub topo: Topology,
    /// `peers[r]` holds the RdmaPeer link to rank `r` (None for `r == rank` or non-adjacent in hub mode).
    pub peers: Vec<Option<RdmaPeer>>,
    pub seq: u64,
}

#[inline]
fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn add_bf16_slice(dst: &mut [u16], src: &[u16]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_bf16(bf16_to_f32(*d) + bf16_to_f32(s));
    }
}

impl RdmaGroup {
    pub fn new(rank: usize, world_size: usize, topo: Topology, peers: Vec<Option<RdmaPeer>>) -> Self {
        assert_eq!(peers.len(), world_size);
        Self {
            rank,
            world_size,
            topo,
            peers,
            seq: 1,
        }
    }

    /// Execute in-place BF16 AllReduce across all ranks using topology-aware algorithm selection:
    /// - Switch 1-Hop Direct: simultaneous fan-out to all `world_size - 1` peers + local sum.
    /// - Switch Recursive Doubling (world_size == 4, >45 KB): 2-stage exchange (`rank^1`, then `rank^2`).
    /// - Hub/Star (when non-full-mesh, e.g. 3-node rank1 <-> rank0 <-> rank2):
    ///   leaves push to hub (rank 0), hub reduces & fans out sum to leaves!
    pub fn allreduce_bf16(&mut self, buf: &mut [u16], slot: usize) {
        let bytes = buf.len() * 2;
        let use_hub = self.topo == Topology::DirectRing && self.world_size >= 3;

        if use_hub {
            // Hub-and-spoke (rank 0 is hub) 2-step exact AllReduce for non-switched 3-node fabrics
            let s = self.seq;
            self.seq += 1;
            if self.rank == 0 {
                // Wait for all spokes to write their partials, sum into `buf`, then broadcast back!
                for r in 1..self.world_size {
                    let p = self.peers[r].as_ref().unwrap();
                    p.wait_slot(slot, bytes, s);
                    let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                    add_bf16_slice(buf, rx);
                }
                for r in 1..self.world_size {
                    let p = self.peers[r].as_ref().unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot) as *mut u8, bytes);
                    }
                    p.write_slot(slot, bytes, s);
                }
            } else {
                // Spoke sends partial to hub (rank 0), then waits for reduced sum back
                let p = self.peers[0].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
                p.wait_slot(slot, bytes, s);
                unsafe {
                    std::ptr::copy_nonoverlapping(p.rx_slot(slot) as *const u8, buf.as_mut_ptr() as *mut u8, bytes);
                }
            }
            return;
        }

        let algo = select_allreduce_algo(self.topo, self.world_size, bytes, false);
        if self.world_size == 4 && algo == CollectiveAlgo::SwitchRecursiveDoubling {
            // 2-stage Recursive Doubling: step 0 exchanges with rank^1, step 1 exchanges with rank^2
            for step in 0..2 {
                let partner = self.rank ^ (1 << step);
                let s = self.seq;
                self.seq += 1;
                let p = self.peers[partner].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
                p.wait_slot(slot, bytes, s);
                let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx);
            }
        } else {
            // Switch 1-Hop Direct (optimal for <=45 KB and all p99-sensitive collectives on CRS812!)
            let s = self.seq;
            self.seq += 1;
            for r in 0..self.world_size {
                if r == self.rank {
                    continue;
                }
                let p = self.peers[r].as_ref().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr() as *const u8, p.tx_slot(slot) as *mut u8, bytes);
                }
                p.write_slot(slot, bytes, s);
            }
            for r in 0..self.world_size {
                if r == self.rank {
                    continue;
                }
                let p = self.peers[r].as_ref().unwrap();
                p.wait_slot(slot, bytes, s);
                let rx = unsafe { std::slice::from_raw_parts(p.rx_slot(slot) as *const u16, buf.len()) };
                add_bf16_slice(buf, rx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_collective_selection() {
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 11264, false),
            CollectiveAlgo::SwitchOneHopDirect
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 90112, false),
            CollectiveAlgo::SwitchRecursiveDoubling
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 90112, true),
            CollectiveAlgo::SwitchOneHopDirect
        );
        assert_eq!(
            select_allreduce_algo(Topology::Switch, 4, 262144, false),
            CollectiveAlgo::RingBandwidthOptimal
        );
        assert_eq!(
            select_allreduce_algo(Topology::DirectRing, 4, 11264, false),
            CollectiveAlgo::RingTwoHopBidir
        );
    }

    #[test]
    fn test_bf16_sum_precision() {
        let mut a: Vec<u16> = vec![1.5f32, -2.25, 0.75, 10.0].into_iter().map(f32_to_bf16).collect();
        let b: Vec<u16> = vec![0.5f32, 1.25, -0.25, 5.5].into_iter().map(f32_to_bf16).collect();
        add_bf16_slice(&mut a, &b);
        let got: Vec<f32> = a.into_iter().map(bf16_to_f32).collect();
        assert_eq!(got, vec![2.0, -1.0, 0.5, 15.5]);
    }
}
