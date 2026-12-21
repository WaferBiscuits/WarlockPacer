use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"J4CCKPT1";

pub struct CheckpointState {
    pub step: u64,
    pub epoch: u32,
    pub states_seen: u64,
    pub shard_id: u32,
    pub row_group: u32,
    pub game_idx: u32,
    pub config_hash: u64,
    pub obs_hash: u64,
    pub payload: Vec<u8>,
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in data {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3u64);
    }
    hash
}

fn encode_state(state: &CheckpointState) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + 8 * 4 + 4 * 3 + 8 + state.payload.len() + 8);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&state.step.to_le_bytes());
    buf.extend_from_slice(&state.epoch.to_le_bytes());
    buf.extend_from_slice(&state.states_seen.to_le_bytes());
    buf.extend_from_slice(&state.shard_id.to_le_bytes());
    buf.extend_from_slice(&state.row_group.to_le_bytes());
    buf.extend_from_slice(&state.game_idx.to_le_bytes());
    buf.extend_from_slice(&state.config_hash.to_le_bytes());
    buf.extend_from_slice(&state.obs_hash.to_le_bytes());
    buf.extend_from_slice(&(state.payload.len() as u64).to_le_bytes());
    buf.extend_from_slice(&state.payload);
    let digest = fnv1a64(&buf);
    buf.extend_from_slice(&digest.to_le_bytes());
    buf
}

fn take_u64(buf: &[u8], offset: &mut usize) -> Result<u64, String> {
    let end = *offset + 8;
    let slice = buf.get(*offset..end).ok_or_else(|| "truncated u64".to_string())?;
    *offset = end;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn take_u32(buf: &[u8], offset: &mut usize) -> Result<u32, String> {
    let end = *offset + 4;
    let slice = buf.get(*offset..end).ok_or_else(|| "truncated u32".to_string())?;
    *offset = end;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

pub fn write_atomic(path: &Path, state: &CheckpointState) -> Result<u64, String> {
    let bytes = encode_state(state);
    let tmp_path = path.with_extension("tmp");
    let mut file = File::create(&tmp_path).map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(|e| e.to_string())?;
    Ok(bytes.len() as u64)
}

pub fn read_verified(
    path: &Path,
    expected_config_hash: u64,
    expected_obs_hash: u64,
) -> Result<CheckpointState, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    if buf.len() < 8 + 8 {
        return Err("checkpoint too short".to_string());
    }
    let body_len = buf.len() - 8;
    let expected_digest = u64::from_le_bytes(buf[body_len..].try_into().unwrap());
    let actual_digest = fnv1a64(&buf[..body_len]);
    if expected_digest != actual_digest {
        return Err("checkpoint checksum mismatch".to_string());
    }
    if &buf[..8] != MAGIC {
        return Err("invalid checkpoint magic".to_string());
    }
    let mut offset = 8usize;
    let step = take_u64(&buf, &mut offset)?;
    let epoch = take_u32(&buf, &mut offset)?;
    let states_seen = take_u64(&buf, &mut offset)?;
    let shard_id = take_u32(&buf, &mut offset)?;
    let row_group = take_u32(&buf, &mut offset)?;
    let game_idx = take_u32(&buf, &mut offset)?;
    let config_hash = take_u64(&buf, &mut offset)?;
    let obs_hash = take_u64(&buf, &mut offset)?;
    if config_hash != expected_config_hash || obs_hash != expected_obs_hash {
        return Err("checkpoint hash mismatch".to_string());
    }
    let payload_len = take_u64(&buf, &mut offset)? as usize;
    let end = offset + payload_len;
    if end != body_len {
        return Err("checkpoint payload length mismatch".to_string());
    }
    Ok(CheckpointState {
        step,
        epoch,
        states_seen,
        shard_id,
        row_group,
        game_idx,
        config_hash,
        obs_hash,
        payload: buf[offset..end].to_vec(),
    })
}

pub fn run_roundtrip_smoke(path: &Path) -> Result<String, String> {
    let original = CheckpointState {
        step: 200,
        epoch: 1,
        states_seen: 204_800,
        shard_id: 0,
        row_group: 3,
        game_idx: 42,
        config_hash: 0xABCD_1234_5678_90EF,
        obs_hash: 0x0001_0056_0029_0046,
        payload: vec![7u8; 256],
    };
    let size = write_atomic(path, &original)?;
    let restored = read_verified(path, original.config_hash, original.obs_hash)?;
    let matched = restored.step == original.step
        && restored.epoch == original.epoch
        && restored.states_seen == original.states_seen
        && restored.shard_id == original.shard_id
        && restored.row_group == original.row_group
        && restored.game_idx == original.game_idx
        && restored.payload == original.payload;
    let _ = fs::remove_file(path);
    if !matched {
        return Err("roundtrip state mismatch".to_string());
    }
    Ok(format!(
        "{{\n  \"roundtrip_ok\": true,\n  \"bytes_written\": {},\n  \"step\": {},\n  \"states_seen\": {}\n}}",
        size, restored.step, restored.states_seen
    ))
}
