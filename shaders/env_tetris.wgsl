// =========================================================================
// TETRIS — PufferLib Ocean GPU Environment (234-dim obs, 7 discrete actions)
// =========================================================================
// Full 10x20 Tetris with 7-bag piece deck, Hold slot, Hard Drop, and rising
// garbage lines! Edit constants or reward below & press Run / Ctrl+S / :w.
//
// Actions:
//   0 = No-op   1 = Left   2 = Right   3 = Rotate   4 = Soft Drop
//   5 = Hard Drop          6 = Hold / Swap Piece
//
// EnvState layout:
//   extra_uints[0..24]  = 200 board cells packed as 4-bit nibbles (0=empty, 1..7=piece, 8..14=garbage)
//   extra_uints[25..26] = 14-piece double 7-bag deck packed as 4-bit nibbles (0..6)
//   float_0 = episode_return   int_0 = score         int_1 = tick
//   int_2   = lines_cleared    int_3 = level         int_4 = fall_timer
//   mask_0  = piece | (rot<<4) | (row<<8) | (column<<16) | ((hold_piece+1)<<24)
//   mask_1  = deck_position | (can_swap<<8) | (ticks_per_fall<<16) | (ticks_per_garbage<<24)
//   mask_2  = garbage_timer    previous_action = action taken on the previous step
// =========================================================================

// --- Quick Tweaks ---
const TETRIS_ACTION_NOOP: f32      = 0.0;
const TETRIS_ACTION_LEFT: f32      = 1.0;
const TETRIS_ACTION_RIGHT: f32     = 2.0;
const TETRIS_ACTION_ROTATE: f32    = 3.0;
const TETRIS_ACTION_SOFT_DROP: f32 = 4.0;
const TETRIS_ACTION_HARD_DROP: f32 = 5.0;
const TETRIS_ACTION_HOLD: f32      = 6.0;

const TETRIS_START_FALL_TICKS: u32    = 6u;     // Initial gravity period (ticks per fall)
const TETRIS_START_GARBAGE_TICKS: u32 = 100u;   // Initial garbage line interval (ticks)
const TETRIS_GARBAGE_START_TICK: i32  = 500;    // Tick when rising garbage begins
const TETRIS_ROTATE_REWARD: f32       = 0.01;   // Shaping bonus on valid rotation
const TETRIS_HARD_DROP_REWARD: f32    = 0.02;   // Shaping bonus per row hard-dropped
const TETRIS_MAX_TICKS: i32           = 10000;  // Episode tick cap

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn tetris_compute_reward(
    lines_cleared_step: u32,
    did_rotate: bool,
    hard_drop_rows: u32,
    action: f32,
    previous_action: f32,
) -> f32 {
    var reward = 0.0;
    if (lines_cleared_step == 1u)      { reward = reward + 0.1; }
    else if (lines_cleared_step == 2u) { reward = reward + 0.3; }
    else if (lines_cleared_step == 3u) { reward = reward + 0.5; }
    else if (lines_cleared_step >= 4u) { reward = reward + 1.0; }

    if (did_rotate) {
        reward = reward + TETRIS_ROTATE_REWARD;
    }
    reward = reward + f32(hard_drop_rows) * TETRIS_HARD_DROP_REWARD;

    return reward;
}

// --- Tetromino Shape Bitmasks (7 pieces x 4 rotations, 4x4 bit grid) ---
const TETRIS_SHAPES = array<u32, 28>(
    0x0033u, 0x0033u, 0x0033u, 0x0033u, // 0: O
    0x1111u, 0x000Fu, 0x1111u, 0x000Fu, // 1: I
    0x0231u, 0x0036u, 0x0231u, 0x0036u, // 2: S
    0x0132u, 0x0063u, 0x0132u, 0x0063u, // 3: Z
    0x0232u, 0x0072u, 0x0131u, 0x0027u, // 4: T
    0x0311u, 0x0017u, 0x0223u, 0x0074u, // 5: L
    0x0322u, 0x0071u, 0x0113u, 0x0047u  // 6: J
);
const TETRIS_PIECE_WIDTH = array<u32, 28>(
    2u, 2u, 2u, 2u,
    1u, 4u, 1u, 4u,
    2u, 3u, 2u, 3u,
    2u, 3u, 2u, 3u,
    2u, 3u, 2u, 3u,
    2u, 3u, 2u, 3u,
    2u, 3u, 2u, 3u
);
const TETRIS_PIECE_HEIGHT = array<u32, 28>(
    2u, 2u, 2u, 2u,
    4u, 1u, 4u, 1u,
    3u, 2u, 3u, 2u,
    3u, 2u, 3u, 2u,
    3u, 2u, 3u, 2u,
    3u, 2u, 3u, 2u,
    3u, 2u, 3u, 2u
);

// --- Packed Board & Deck Accessors ---
fn tetris_get_cell(state: ptr<function, EnvState>, cell_index: u32) -> u32 {
    return ((*state).extra_uints[cell_index >> 3u] >> ((cell_index & 7u) * 4u)) & 0xFu;
}

fn tetris_set_cell(state: ptr<function, EnvState>, cell_index: u32, cell_value: u32) {
    let word_index = cell_index >> 3u;
    let bit_shift = (cell_index & 7u) * 4u;
    (*state).extra_uints[word_index] = ((*state).extra_uints[word_index] & ~(0xFu << bit_shift)) | ((cell_value & 0xFu) << bit_shift);
}

fn tetris_get_deck(state: ptr<function, EnvState>, deck_index: u32) -> u32 {
    let word_index = 25u + (deck_index >> 3u);
    let bit_shift = (deck_index & 7u) * 4u;
    return ((*state).extra_uints[word_index] >> bit_shift) & 0xFu;
}

fn tetris_set_deck(state: ptr<function, EnvState>, deck_index: u32, piece_id: u32) {
    let word_index = 25u + (deck_index >> 3u);
    let bit_shift = (deck_index & 7u) * 4u;
    (*state).extra_uints[word_index] = ((*state).extra_uints[word_index] & ~(0xFu << bit_shift)) | ((piece_id & 0xFu) << bit_shift);
}

fn tetris_shape_bit(piece_id: u32, rotation: u32, local_row: u32, local_column: u32) -> bool {
    return ((TETRIS_SHAPES[piece_id * 4u + rotation] >> (local_row * 4u + local_column)) & 1u) != 0u;
}

fn tetris_pack_piece_state(piece_id: u32, rotation: u32, row: u32, column: u32, hold_plus_one: u32) -> u32 {
    return (piece_id & 0xFu)
        | ((rotation & 0xFu) << 4u)
        | ((row & 0xFFu) << 8u)
        | ((column & 0xFFu) << 16u)
        | ((hold_plus_one & 0xFFu) << 24u);
}

fn tetris_pack_timers(deck_position: u32, can_swap: u32, ticks_per_fall: u32, ticks_per_garbage: u32) -> u32 {
    return (deck_position & 0xFFu)
        | ((can_swap & 0xFFu) << 8u)
        | ((ticks_per_fall & 0xFFu) << 16u)
        | ((ticks_per_garbage & 0xFFu) << 24u);
}

// Fisher-Yates shuffle one 7-bag of pieces (0..6) into deck[bag_offset..bag_offset+6]
fn tetris_refill_bag(state: ptr<function, EnvState>, bag_offset: u32) {
    var bag = array<u32, 7>(0u, 1u, 2u, 3u, 4u, 5u, 6u);
    for (var swap_position = 6u; swap_position > 0u; swap_position = swap_position - 1u) {
        (*state).random_state = xorshift32((*state).random_state);
        let random_position = (*state).random_state % (swap_position + 1u);
        let saved_piece = bag[swap_position];
        bag[swap_position] = bag[random_position];
        bag[random_position] = saved_piece;
    }
    for (var bag_index = 0u; bag_index < 7u; bag_index = bag_index + 1u) {
        tetris_set_deck(state, bag_offset + bag_index, bag[bag_index]);
    }
}

fn tetris_piece_fits(state: ptr<function, EnvState>, piece_id: u32, rotation: u32, row: u32, column: u32) -> bool {
    let width = TETRIS_PIECE_WIDTH[piece_id * 4u + rotation];
    let height = TETRIS_PIECE_HEIGHT[piece_id * 4u + rotation];
    if (column + width > 10u || row + height > 20u) { return false; }
    for (var local_column = 0u; local_column < width; local_column = local_column + 1u) {
        for (var local_row = 0u; local_row < height; local_row = local_row + 1u) {
            if (tetris_shape_bit(piece_id, rotation, local_row, local_column)
                && tetris_get_cell(state, (row + local_row) * 10u + (column + local_column)) != 0u) {
                return false;
            }
        }
    }
    return true;
}

fn tetris_spawn_next(state: ptr<function, EnvState>) {
    let deck_position = (((*state).mask_1 & 0xFFu) + 1u) % 14u;
    let piece_id = tetris_get_deck(state, deck_position);
    if (deck_position == 0u) {
        tetris_refill_bag(state, 7u);
    } else if (deck_position == 7u) {
        tetris_refill_bag(state, 0u);
    }
    let hold_plus_one = ((*state).mask_0 >> 24u) & 0xFFu;
    (*state).mask_0 = tetris_pack_piece_state(piece_id, 0u, 0u, 5u, hold_plus_one);
    let can_swap = ((*state).mask_1 >> 8u) & 0xFFu;
    let ticks_per_fall = ((*state).mask_1 >> 16u) & 0xFFu;
    let ticks_per_garbage = ((*state).mask_1 >> 24u) & 0xFFu;
    (*state).mask_1 = tetris_pack_timers(deck_position, can_swap, ticks_per_fall, ticks_per_garbage);
    (*state).int_4 = 0; // reset fall timer
}

fn tetris_add_garbage(state: ptr<function, EnvState>, line_count: u32, hole_count: u32, terminal_out: ptr<function, f32>) {
    // Top-out check before pushing board up
    for (var row_index = 0u; row_index < line_count; row_index = row_index + 1u) {
        for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
            if (tetris_get_cell(state, row_index * 10u + column_index) != 0u) {
                *terminal_out = 1.0;
                return;
            }
        }
    }
    // Shift existing board up
    for (var row_index = 0u; row_index < 20u - line_count; row_index = row_index + 1u) {
        for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
            let cell_value = tetris_get_cell(state, (row_index + line_count) * 10u + column_index);
            tetris_set_cell(state, row_index * 10u + column_index, cell_value);
        }
    }
    // Fill bottom rows with garbage blocks + hole_count random gaps
    for (var row_index = 20u - line_count; row_index < 20u; row_index = row_index + 1u) {
        for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
            (*state).random_state = xorshift32((*state).random_state);
            tetris_set_cell(state, row_index * 10u + column_index, 8u + ((*state).random_state % 7u));
        }
        var column_order = array<u32, 10>(0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u);
        for (var swap_position = 9u; swap_position > 0u; swap_position = swap_position - 1u) {
            (*state).random_state = xorshift32((*state).random_state);
            let random_position = (*state).random_state % (swap_position + 1u);
            let saved_column = column_order[swap_position];
            column_order[swap_position] = column_order[random_position];
            column_order[random_position] = saved_column;
        }
        for (var hole_index = 0u; hole_index < hole_count; hole_index = hole_index + 1u) {
            tetris_set_cell(state, row_index * 10u + column_order[hole_index], 0u);
        }
    }
    let piece_id = (*state).mask_0 & 0xFu;
    let rotation = ((*state).mask_0 >> 4u) & 0xFu;
    let row = ((*state).mask_0 >> 8u) & 0xFFu;
    let column = ((*state).mask_0 >> 16u) & 0xFFu;
    let hold_plus_one = ((*state).mask_0 >> 24u) & 0xFFu;
    let shifted_row = select(0u, row - line_count, row > line_count);
    (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, shifted_row, column, hold_plus_one);
}

// --- Reset ---
fn tetris_reset_state(state: ptr<function, EnvState>) {
    (*state).float_0 = 0.0;     // episode_return
    (*state).int_0 = 0;         // score
    (*state).int_1 = 0;         // tick
    (*state).int_2 = 0;         // lines_cleared
    (*state).int_3 = 1;         // game_level
    (*state).int_4 = 0;         // fall_timer
    (*state).mask_2 = 0u;       // garbage_timer
    (*state).previous_action = 0.0; // clear previous action
    for (var word_index = 0u; word_index < 27u; word_index = word_index + 1u) {
        (*state).extra_uints[word_index] = 0u;
    }
    (*state).mask_0 = tetris_pack_piece_state(0u, 0u, 0u, 5u, 0u);
    (*state).mask_1 = tetris_pack_timers(0u, 1u, TETRIS_START_FALL_TICKS, TETRIS_START_GARBAGE_TICKS);

    var ignored_terminal = 0.0;
    tetris_add_garbage(state, 4u, 9u, &ignored_terminal); // Light starter clutter at bottom
    tetris_refill_bag(state, 0u);
    tetris_refill_bag(state, 7u);
    let first_piece = tetris_get_deck(state, 0u);
    (*state).mask_0 = tetris_pack_piece_state(first_piece, 0u, 0u, 5u, 0u);
    tetris_spawn_next(state);
}

// --- Observations (234 floats: 200 board cells + 6 scalars + 3x7 preview + 7 hold one-hot) ---
fn tetris_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 234u;
    for (var cell_index = 0u; cell_index < 200u; cell_index = cell_index + 1u) {
        observations[observation_offset + cell_index] = select(0.0, 1.0, tetris_get_cell(state, cell_index) != 0u);
    }
    let piece_id = (*state).mask_0 & 0xFu;
    let rotation = ((*state).mask_0 >> 4u) & 0xFu;
    let row = ((*state).mask_0 >> 8u) & 0xFFu;
    let column = ((*state).mask_0 >> 16u) & 0xFFu;
    let hold_plus_one = ((*state).mask_0 >> 24u) & 0xFFu;
    // Stamp active falling piece onto board observations as 2.0
    for (var local_row = 0u; local_row < 4u; local_row = local_row + 1u) {
        for (var local_column = 0u; local_column < 4u; local_column = local_column + 1u) {
            if (tetris_shape_bit(piece_id, rotation, local_row, local_column)) {
                observations[observation_offset + (row + local_row) * 10u + (column + local_column)] = 2.0;
            }
        }
    }
    let deck_position = (*state).mask_1 & 0xFFu;
    let can_swap = ((*state).mask_1 >> 8u) & 0xFFu;
    let ticks_per_fall = ((*state).mask_1 >> 16u) & 0xFFu;
    observations[observation_offset + 200u] = f32((*state).int_1) / 10000.0;
    observations[observation_offset + 201u] = f32((*state).int_4) / f32(ticks_per_fall);
    observations[observation_offset + 202u] = f32(row) / 20.0;
    observations[observation_offset + 203u] = f32(column) / 10.0;
    observations[observation_offset + 204u] = f32(rotation);
    observations[observation_offset + 205u] = f32(can_swap);

    for (var slot_index = 0u; slot_index < 28u; slot_index = slot_index + 1u) {
        observations[observation_offset + 206u + slot_index] = 0.0;
    }
    for (var preview_index = 0u; preview_index < 3u; preview_index = preview_index + 1u) {
        let preview_piece = tetris_get_deck(state, (deck_position + preview_index) % 14u);
        observations[observation_offset + 206u + preview_index * 7u + preview_piece] = 1.0;
    }
    if (hold_plus_one > 0u) {
        observations[observation_offset + 227u + (hold_plus_one - 1u)] = 1.0;
    }
}

// --- Lock Piece, Clear Full Rows & Score ---
fn tetris_lock_piece(state: ptr<function, EnvState>, cleared_out: ptr<function, u32>, terminal_out: ptr<function, f32>) {
    let piece_id = (*state).mask_0 & 0xFu;
    let rotation = ((*state).mask_0 >> 4u) & 0xFu;
    let row = ((*state).mask_0 >> 8u) & 0xFFu;
    let column = ((*state).mask_0 >> 16u) & 0xFFu;
    let width = TETRIS_PIECE_WIDTH[piece_id * 4u + rotation];
    let height = TETRIS_PIECE_HEIGHT[piece_id * 4u + rotation];

    // Re-enable Hold swap for the next piece
    let deck_position = (*state).mask_1 & 0xFFu;
    var ticks_per_fall = ((*state).mask_1 >> 16u) & 0xFFu;
    var ticks_per_garbage = ((*state).mask_1 >> 24u) & 0xFFu;
    (*state).mask_1 = tetris_pack_timers(deck_position, 1u, ticks_per_fall, ticks_per_garbage);

    // Stamp locked piece onto grid
    for (var local_column = 0u; local_column < width; local_column = local_column + 1u) {
        for (var local_row = 0u; local_row < height; local_row = local_row + 1u) {
            if (tetris_shape_bit(piece_id, rotation, local_row, local_column)) {
                tetris_set_cell(state, (row + local_row) * 10u + (column + local_column), piece_id + 1u);
            }
        }
    }

    // Check touched rows for line clears
    var row_to_check = i32(row + height) - 1;
    var cleared = 0u;
    for (var check_iter = 0u; check_iter < height; check_iter = check_iter + 1u) {
        var row_is_full = true;
        for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
            if (tetris_get_cell(state, u32(row_to_check) * 10u + column_index) == 0u) {
                row_is_full = false;
                break;
            }
        }
        if (row_is_full) {
            for (var shift_row = u32(row_to_check); shift_row > 0u; shift_row = shift_row - 1u) {
                for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
                    let above_value = tetris_get_cell(state, (shift_row - 1u) * 10u + column_index);
                    tetris_set_cell(state, shift_row * 10u + column_index, above_value);
                }
            }
            for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
                tetris_set_cell(state, column_index, 0u);
            }
            cleared = cleared + 1u;
        } else {
            row_to_check = row_to_check - 1;
        }
    }

    // Award line-clear score & speed up level
    if (cleared > 0u) {
        (*state).int_2 = (*state).int_2 + i32(cleared);
        var score_add = 0;
        if (cleared == 1u) { score_add = 100; }
        else if (cleared == 2u) { score_add = 300; }
        else if (cleared == 3u) { score_add = 500; }
        else { score_add = 1000; }
        (*state).int_0 = (*state).int_0 + score_add;
        *cleared_out = *cleared_out + cleared;

        (*state).int_3 = 1 + (*state).int_2 / 10;
        let next_fall_ticks = max(3, 6 - (*state).int_3 / 4);
        let next_garbage_ticks = max(40, i32(100.0 - 7.0 * sqrt(f32((*state).int_3))));
        ticks_per_fall = u32(next_fall_ticks);
        ticks_per_garbage = u32(next_garbage_ticks);
        (*state).mask_1 = tetris_pack_timers(deck_position, 1u, ticks_per_fall, ticks_per_garbage);
    }

    // Spawn next piece or terminate if blocked at spawn
    let next_piece = tetris_get_deck(state, (deck_position + 1u) % 14u);
    if (tetris_piece_fits(state, next_piece, 0u, 0u, 5u)) {
        tetris_spawn_next(state);
    } else {
        *terminal_out = 1.0;
    }
}

// --- Controls, Gravity & Rising Garbage ---
fn tetris_step_environment(environment_index: u32, state: ptr<function, EnvState>, action: f32) {
    let previous_action = (*state).previous_action;
    let action_code = i32(action);
    var lines_cleared_step = 0u;
    var did_rotate = false;
    var hard_drop_rows = 0u;
    var terminal_flag = 0.0;
    (*state).int_1 = (*state).int_1 + 1;   // tick
    (*state).int_4 = (*state).int_4 + 1;   // fall_timer
    (*state).mask_2 = (*state).mask_2 + 1u; // garbage_timer

    var piece_id = (*state).mask_0 & 0xFu;
    var rotation = ((*state).mask_0 >> 4u) & 0xFu;
    var row = ((*state).mask_0 >> 8u) & 0xFFu;
    var column = ((*state).mask_0 >> 16u) & 0xFFu;
    let hold_plus_one = ((*state).mask_0 >> 24u) & 0xFFu;

    // 1. Apply agent action
    if (action_code == 1) { // LEFT
        if (column > 0u && tetris_piece_fits(state, piece_id, rotation, row, column - 1u)) {
            column = column - 1u;
            (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, row, column, hold_plus_one);
        }
    } else if (action_code == 2) { // RIGHT
        if (tetris_piece_fits(state, piece_id, rotation, row, column + 1u)) {
            column = column + 1u;
            (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, row, column, hold_plus_one);
        }
    } else if (action_code == 3) { // ROTATE
        let next_rotation = (rotation + 1u) & 3u;
        if (tetris_piece_fits(state, piece_id, next_rotation, row, column)) {
            rotation = next_rotation;
            (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, row, column, hold_plus_one);
            did_rotate = true;
        }
    } else if (action_code == 4) { // SOFT_DROP
        if (tetris_piece_fits(state, piece_id, rotation, row + 1u, column)) {
            row = row + 1u;
            (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, row, column, hold_plus_one);
            (*state).int_0 = (*state).int_0 + 1;
        }
    } else if (action_code == 6) { // HOLD / SWAP
        let deck_position = (*state).mask_1 & 0xFFu;
        let can_swap = ((*state).mask_1 >> 8u) & 0xFFu;
        let ticks_per_fall = ((*state).mask_1 >> 16u) & 0xFFu;
        let ticks_per_garbage = ((*state).mask_1 >> 24u) & 0xFFu;
        if (can_swap != 0u) {
            if (hold_plus_one == 0u) {
                let held_piece = piece_id;
                tetris_spawn_next(state);
                let spawned_piece = (*state).mask_0 & 0xFu;
                let spawned_rotation = ((*state).mask_0 >> 4u) & 0xFu;
                let spawned_row = ((*state).mask_0 >> 8u) & 0xFFu;
                let spawned_column = ((*state).mask_0 >> 16u) & 0xFFu;
                (*state).mask_0 = tetris_pack_piece_state(spawned_piece, spawned_rotation, spawned_row, spawned_column, held_piece + 1u);
                let next_deck_position = (*state).mask_1 & 0xFFu;
                (*state).mask_1 = tetris_pack_timers(next_deck_position, 0u, ticks_per_fall, ticks_per_garbage);
            } else {
                let swap_piece = hold_plus_one - 1u;
                if (tetris_piece_fits(state, swap_piece, rotation, row, column)) {
                    tetris_set_deck(state, deck_position, swap_piece);
                    (*state).mask_0 = tetris_pack_piece_state(swap_piece, 0u, 0u, 5u, piece_id + 1u);
                    (*state).mask_1 = tetris_pack_timers(deck_position, 0u, ticks_per_fall, ticks_per_garbage);
                    (*state).int_4 = 0;
                }
            }
        }
    } else if (action_code == 5) { // HARD_DROP
        while (tetris_piece_fits(state, piece_id, rotation, row + 1u, column)) {
            row = row + 1u;
            hard_drop_rows = hard_drop_rows + 1u;
        }
        (*state).mask_0 = tetris_pack_piece_state(piece_id, rotation, row, column, hold_plus_one);
        (*state).int_0 = (*state).int_0 + 2;
        tetris_lock_piece(state, &lines_cleared_step, &terminal_flag);
    }

    // 2. Gravity fall
    let fall_period = i32(((*state).mask_1 >> 16u) & 0xFFu);
    if ((*state).int_4 >= fall_period) {
        (*state).int_4 = 0;
        let current_piece = (*state).mask_0 & 0xFu;
        let current_rotation = ((*state).mask_0 >> 4u) & 0xFu;
        let current_row = ((*state).mask_0 >> 8u) & 0xFFu;
        let current_column = ((*state).mask_0 >> 16u) & 0xFFu;
        let current_hold_plus_one = ((*state).mask_0 >> 24u) & 0xFFu;
        if (tetris_piece_fits(state, current_piece, current_rotation, current_row + 1u, current_column)) {
            (*state).mask_0 = tetris_pack_piece_state(current_piece, current_rotation, current_row + 1u, current_column, current_hold_plus_one);
        } else {
            tetris_lock_piece(state, &lines_cleared_step, &terminal_flag);
        }
    }

    // 3. Rising garbage lines after TETRIS_GARBAGE_START_TICK ticks
    let garbage_period = ((*state).mask_1 >> 24u) & 0xFFu;
    if ((*state).int_1 >= TETRIS_GARBAGE_START_TICK && (*state).mask_2 >= garbage_period) {
        (*state).mask_2 = 0u;
        let hole_count = u32(min(5, max(1, (*state).int_3 / 8)));
        tetris_add_garbage(state, 1u, hole_count, &terminal_flag);
    }

    let step_reward = tetris_compute_reward(
        lines_cleared_step,
        did_rotate,
        hard_drop_rows,
        action,
        previous_action,
    );
    (*state).float_0 = (*state).float_0 + step_reward;
    (*state).previous_action = action;

    // 4. Episode termination & logging
    if (terminal_flag != 0.0 || (*state).int_1 >= TETRIS_MAX_TICKS) {
        terminal_flag = 1.0;
        (*state).log_score = (*state).log_score + f32((*state).int_0);
        (*state).log_performance = (*state).log_performance + f32((*state).int_0) / 150000.0;
        (*state).log_length = (*state).log_length + f32((*state).int_1);
        (*state).log_count = (*state).log_count + 1.0;
        tetris_reset_state(state);
    }

    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    tetris_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    tetris_reset_state(&state);
    tetris_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    tetris_step_environment(environment_index, &state, actions[environment_index]);
    environments[environment_index] = state;
}

// --- Self-Contained GPU Renderer (runs only on the 16 visible grid cells) ---
// Normalized canvas: (0,0)=top-left, (1,1)=bottom-right, RGB in [0,1], max 256 primitives.
// Helpers: draw_background, draw_rect, draw_rect_outline, draw_circle, draw_line, draw_bar.
@compute @workgroup_size(16, 1, 1)
fn env_draw(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let view_index = global_id.x;
    if (view_index >= environment_params.batch_size) { return; }
    let state = environments[view_index];
    draw_begin(view_index);
    draw_background(view_index, 0.03, 0.06, 0.08);

    let board_left = 0.25;
    let board_top = 0.04;
    let cell_width = 0.05;
    let cell_height = 0.046;
    draw_rect_outline(view_index, board_left, board_top, cell_width * 10.0, cell_height * 20.0, 0.16, 0.40, 0.46);

    // Locked board cells (200 nibbles packed in extra_uints[0..24])
    for (var row_index = 0u; row_index < 20u; row_index = row_index + 1u) {
        for (var column_index = 0u; column_index < 10u; column_index = column_index + 1u) {
            let cell_index = row_index * 10u + column_index;
            let word = state.extra_uints[cell_index >> 3u];
            let nibble = (word >> ((cell_index & 7u) * 4u)) & 0xFu;
            if (nibble > 0u) {
                var red = 0.55; var green = 0.62; var blue = 0.68;
                if (nibble == 1u)      { red = 0.96; green = 0.86; blue = 0.24; }
                else if (nibble == 2u) { red = 0.20; green = 0.90; blue = 0.95; }
                else if (nibble == 3u) { red = 0.85; green = 0.38; blue = 0.95; }
                else if (nibble == 4u) { red = 0.30; green = 0.90; blue = 0.45; }
                else if (nibble == 5u) { red = 0.95; green = 0.32; blue = 0.36; }
                else if (nibble == 6u) { red = 0.32; green = 0.52; blue = 0.96; }
                else if (nibble == 7u) { red = 0.96; green = 0.58; blue = 0.22; }
                draw_rect(view_index, board_left + f32(column_index) * cell_width + 0.002, board_top + f32(row_index) * cell_height + 0.002, cell_width - 0.004, cell_height - 0.004, red, green, blue);
            }
        }
    }

    // Active falling tetromino
    let piece_type = state.mask_0 & 0xFu;
    let piece_rotation = (state.mask_0 >> 4u) & 0x3u;
    let piece_row = i32((state.mask_0 >> 8u) & 0xFFu);
    let piece_column = i32((state.mask_0 >> 16u) & 0xFFu);
    let shape_bits = TETRIS_SHAPES[piece_type * 4u + piece_rotation];
    for (var local_row = 0; local_row < 4; local_row = local_row + 1) {
        for (var local_column = 0; local_column < 4; local_column = local_column + 1) {
            let bit_index = u32(local_row * 4 + local_column);
            if (((shape_bits >> bit_index) & 1u) != 0u) {
                let draw_row = piece_row + local_row;
                let draw_column = piece_column + local_column;
                if (draw_row >= 0 && draw_row < 20 && draw_column >= 0 && draw_column < 10) {
                    draw_rect(view_index, board_left + f32(draw_column) * cell_width + 0.002, board_top + f32(draw_row) * cell_height + 0.002, cell_width - 0.004, cell_height - 0.004, 1.0, 0.95, 0.85);
                }
            }
        }
    }
}
