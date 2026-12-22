// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (c) 2024 Jong4C contributors

use ndarray::{Array1, Array2};

use super::PlayerState;

const OBX_PLANES: usize = 56;
const OBX_SCALARS: usize = 29;
const OBX_TILES: usize = 34;
const OBX_ACTIONS: usize = 46;
const OBX_PASS_SLOT: usize = 45;

impl PlayerState {
    #[must_use]
    pub fn encode_obs_compact(&self, at_kan_select: bool) -> (Array2<f32>, Array1<f32>, Array1<bool>) {
        let mut planes = Array2::<f32>::zeros((OBX_PLANES, OBX_TILES));
        let mut scalars = Array1::<f32>::zeros(OBX_SCALARS);

        for (tid, &count) in self.tehai.iter().enumerate() {
            let count = count.min(4) as u32;
            for row in 0..4u32 {
                if count > row {
                    planes[[row as usize, tid]] = 1.0;
                }
            }
        }

        for (index, has_aka) in self.akas_in_hand.iter().enumerate() {
            if *has_aka {
                planes[[4 + index, 4 + 9 * index]] = 1.0;
            }
        }

        for indicator in self.dora_indicators.iter() {
            planes[[7, indicator.deaka().as_usize()]] = 1.0;
        }

        if let Some(sutehai) = self.riichi_sutehais[0] {
            planes[[8, sutehai.tile.deaka().as_usize()]] = 1.0;
        }

        for (slot, meld) in self.fuuro_overview[0].iter().enumerate() {
            if slot >= 4 {
                break;
            }
            for tile in meld.iter() {
                planes[[9 + slot, tile.deaka().as_usize()]] = 1.0;
                if tile.is_aka() {
                    planes[[13, tile.deaka().as_usize()]] = 1.0;
                }
            }
        }

        let max_kawa_len = self.kawa.iter().map(|k| k.len()).max().unwrap_or(0);
        for player in 0..4usize {
            for (turn, slot) in self.kawa[player].iter().enumerate() {
                let Some(item) = slot else { continue };
                let sutehai = item.sutehai;
                let tid = sutehai.tile.deaka().as_usize();
                planes[[14 + player, tid]] = 1.0;
                let behind = max_kawa_len.saturating_sub(1 + turn);
                planes[[18 + player, tid]] = (-0.2 * behind as f32).exp();
                if sutehai.is_tedashi {
                    planes[[22 + player, tid]] = 1.0;
                }
                if sutehai.is_riichi {
                    planes[[26 + player, tid]] = 1.0;
                }
            }
        }

        for player in 0..4usize {
            for meld in self.fuuro_overview[player].iter() {
                let mut head = None;
                let mut uniform = true;
                for tile in meld.iter() {
                    let tid = tile.deaka().as_usize();
                    match head {
                        None => head = Some(tid),
                        Some(known) => {
                            if known != tid {
                                uniform = false;
                            }
                        }
                    }
                }
                let row = match (uniform, meld.len()) {
                    (true, 4) => 38,
                    (true, _) => 34,
                    (false, _) => 30,
                };
                for tile in meld.iter() {
                    planes[[row + player, tile.deaka().as_usize()]] = 1.0;
                }
            }
            for ankan in self.ankan_overview[player].iter() {
                for tile in ankan.iter() {
                    planes[[38 + player, tile.deaka().as_usize()]] = 1.0;
                }
            }
        }

        for (tid, &count) in self.tiles_seen.iter().enumerate() {
            let count = count.min(4) as u32;
            for row in 0..4u32 {
                if count > row {
                    planes[[42 + row as usize, tid]] = 1.0;
                }
            }
        }

        for (index, seen) in self.akas_seen.iter().enumerate() {
            if *seen {
                planes[[46 + index, 4 + 9 * index]] = 1.0;
            }
        }

        if let Some(tile) = self.last_self_tsumo {
            planes[[49, tile.deaka().as_usize()]] = 1.0;
        }

        for (tid, waiting) in self.waits.iter().enumerate() {
            if *waiting {
                planes[[50, tid]] = 1.0;
            }
        }

        for (tid, forbidden) in self.forbidden_tiles.iter().enumerate() {
            if *forbidden {
                planes[[51, tid]] = 1.0;
            }
        }

        for (tid, discarded) in self.discarded_tiles.iter().enumerate() {
            if *discarded {
                planes[[52, tid]] = 1.0;
            }
        }

        for player in 1..4usize {
            if let Some(sutehai) = self.riichi_sutehais[player] {
                planes[[53, sutehai.tile.deaka().as_usize()]] = 1.0;
            }
        }

        if let Some(tile) = self.last_kawa_tile {
            planes[[54, tile.deaka().as_usize()]] = 1.0;
        }

        for (tid, factor) in self.dora_factor.iter().enumerate() {
            if *factor > 0 {
                planes[[55, tid]] = 1.0;
            }
        }

        for player in 0..4usize {
            scalars[player] = self.scores[player].clamp(0, 30_000) as f32 / 30_000.0;
        }
        scalars[4] = f32::from(self.kyotaku) / 10.0;
        scalars[5] = f32::from(self.honba) / 10.0;
        scalars[6] = self.bakaze.as_usize() as f32 / 4.0;
        scalars[7] = self.jikaze.as_usize() as f32 / 4.0;
        scalars[8] = f32::from(self.tiles_left) / 69.0;
        scalars[9] = f32::from(self.at_turn) / 17.0;
        scalars[10] = self.shanten.max(0) as f32 / 8.0;
        scalars[11] = f32::from(u8::from(self.riichi_declared[0]));
        scalars[12] = f32::from(u8::from(self.riichi_accepted[0]));
        scalars[13] = f32::from(u8::from(self.is_menzen));
        scalars[14] = f32::from(u8::from(self.at_furiten));
        scalars[15] = f32::from(u8::from(self.at_ippatsu));
        scalars[16] = f32::from(u8::from(self.at_rinshan));
        scalars[17] = f32::from(u8::from(self.is_all_last));
        scalars[18] = f32::from(u8::from(self.oya == 0));
        scalars[19] = f32::from(u8::from(self.can_w_riichi));
        for player in 0..4usize {
            scalars[20 + player] = self.fuuro_overview[player].len().min(4) as f32 / 4.0;
            scalars[24 + player] = self.kawa[player].len().min(24) as f32 / 24.0;
        }
        scalars[28] = f32::from(self.doras_seen) / 20.0;

        let mut mask = Array1::<bool>::default(OBX_ACTIONS);
        let cans = self.last_cans;

        if cans.can_pass() {
            if let Some(tile) = self.last_kawa_tile {
                let tile_id = tile.deaka().as_usize();
                if !at_kan_select {
                    mask[OBX_PASS_SLOT] = true;
                } else if cans.can_daiminkan {
                    mask[tile_id] = true;
                }
            }
        }

        if cans.can_discard {
            for (tile_slot, &allowed) in self.discard_candidates_aka().iter().enumerate() {
                if allowed && !at_kan_select {
                    mask[tile_slot] = true;
                }
            }
        }

        if cans.can_riichi && !at_kan_select {
            mask[37] = true;
        }
        if cans.can_chi_low && !at_kan_select {
            mask[38] = true;
        }
        if cans.can_chi_mid && !at_kan_select {
            mask[39] = true;
        }
        if cans.can_chi_high && !at_kan_select {
            mask[40] = true;
        }
        if cans.can_pon && !at_kan_select {
            mask[41] = true;
        }
        if cans.can_daiminkan && !at_kan_select {
            mask[42] = true;
        }

        if cans.can_ankan {
            if at_kan_select {
                for tile in self.ankan_candidates.iter() {
                    mask[tile.as_usize()] = true;
                }
            } else {
                mask[42] = true;
            }
        }

        if cans.can_kakan {
            if at_kan_select {
                for tile in self.kakan_candidates.iter() {
                    mask[tile.as_usize()] = true;
                }
            } else {
                mask[42] = true;
            }
        }

        if cans.can_agari() && !at_kan_select {
            mask[43] = true;
        }
        if cans.can_ryukyoku && !at_kan_select {
            mask[44] = true;
        }

        (planes, scalars, mask)
    }
}
