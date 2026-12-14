// Shared WebGPU environment state, bindings, and PRNG helpers.
// EnvState is strictly 64 32-bit words (256 bytes) to match native/main.cpp ViewEnv.
struct EnvParams {
    batch_size: u32,
    environment_kind: u32,
    seed: u32,
    padding_0: u32,
};

struct EnvState {
    float_0: f32, float_1: f32, float_2: f32, float_3: f32,
    float_4: f32, float_5: f32, float_6: f32, float_7: f32,
    int_0: i32, int_1: i32, int_2: i32, int_3: i32,
    int_4: i32, random_state: u32, previous_action: f32, reserved_u32: u32,
    mask_0: u32, mask_1: u32, mask_2: u32, mask_3: u32,
    log_score: f32, log_performance: f32, log_length: f32, log_count: f32,
    extra_floats: array<f32, 12>,
    extra_uints: array<u32, 28>,
};

@group(0) @binding(0) var<storage, read_write> environments: array<EnvState>;
@group(0) @binding(1) var<storage, read> actions: array<f32>;
@group(0) @binding(2) var<storage, read_write> observations: array<f32>;
@group(0) @binding(3) var<storage, read_write> rewards: array<f32>;
@group(0) @binding(4) var<storage, read_write> terminals: array<f32>;
@group(1) @binding(0) var<uniform> environment_params: EnvParams;

const PI: f32 = 3.14159265358979323846;

fn xorshift32(seed_value: u32) -> u32 {
    var mixed = select(0xA341316Cu, seed_value, seed_value != 0u);
    mixed = mixed ^ (mixed << 13u);
    mixed = mixed ^ (mixed >> 17u);
    mixed = mixed ^ (mixed << 5u);
    return select(0xA341316Cu, mixed, mixed != 0u);
}

fn random_float(seed_value: u32) -> f32 {
    return f32(seed_value & 0x00FFFFFFu) / 16777216.0;
}

fn initialize_environment_base(state: ptr<function, EnvState>, environment_index: u32) {
    (*state).random_state = (environment_index + 1u) + environment_params.seed * 17u;
    (*state).previous_action = 0.0;
    (*state).log_score = 0.0;
    (*state).log_performance = 0.0;
    (*state).log_length = 0.0;
    (*state).log_count = 0.0;
}

// --- Optional Self-Contained 2D Drawing API (used only by fn env_draw on the 16 visible cells) ---
// Normalized canvas coordinates: (0, 0) = top-left, (1, 1) = bottom-right. RGB values in [0, 1].
const MAX_DRAW_COMMANDS: u32 = 256u;

@group(0) @binding(8) var<storage, read_write> draw_counts: array<u32>;
@group(0) @binding(9) var<storage, read_write> draw_commands: array<f32>;

fn draw_begin(view_index: u32) {
    draw_counts[view_index] = 0u;
}

fn draw_push(
    view_index: u32,
    command_kind: f32,
    param_x: f32,
    param_y: f32,
    param_width: f32,
    param_height: f32,
    red: f32,
    green: f32,
    blue: f32,
) {
    let count = draw_counts[view_index];
    if (count >= MAX_DRAW_COMMANDS) { return; }
    let base = (view_index * MAX_DRAW_COMMANDS + count) * 8u;
    draw_commands[base + 0u] = command_kind;
    draw_commands[base + 1u] = param_x;
    draw_commands[base + 2u] = param_y;
    draw_commands[base + 3u] = param_width;
    draw_commands[base + 4u] = param_height;
    draw_commands[base + 5u] = red;
    draw_commands[base + 6u] = green;
    draw_commands[base + 7u] = blue;
    draw_counts[view_index] = count + 1u;
}

fn draw_background(view_index: u32, red: f32, green: f32, blue: f32) {
    draw_push(view_index, 5.0, 0.0, 0.0, 1.0, 1.0, red, green, blue);
}

fn draw_rect(view_index: u32, left_x: f32, top_y: f32, width: f32, height: f32, red: f32, green: f32, blue: f32) {
    draw_push(view_index, 1.0, left_x, top_y, width, height, red, green, blue);
}

fn draw_rect_outline(view_index: u32, left_x: f32, top_y: f32, width: f32, height: f32, red: f32, green: f32, blue: f32) {
    draw_push(view_index, 4.0, left_x, top_y, width, height, red, green, blue);
}

fn draw_circle(view_index: u32, center_x: f32, center_y: f32, radius: f32, red: f32, green: f32, blue: f32) {
    draw_push(view_index, 2.0, center_x, center_y, radius, 0.0, red, green, blue);
}

fn draw_line(view_index: u32, start_x: f32, start_y: f32, end_x: f32, end_y: f32, red: f32, green: f32, blue: f32) {
    draw_push(view_index, 3.0, start_x, start_y, end_x, end_y, red, green, blue);
}

fn draw_bar(view_index: u32, left_x: f32, top_y: f32, width: f32, height: f32, fraction: f32, red: f32, green: f32, blue: f32) {
    let clamped = clamp(fraction, 0.0, 1.0);
    draw_rect(view_index, left_x, top_y, width, height, 0.12, 0.18, 0.22);
    if (clamped > 0.001) {
        draw_rect(view_index, left_x, top_y, width * clamped, height, red, green, blue);
    }
}
