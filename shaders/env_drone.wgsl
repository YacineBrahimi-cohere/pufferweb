// =========================================================================
// DRONE — PufferLib Ocean 6-DOF Quadrotor GPU Env (23-dim obs, 4D continuous)
// =========================================================================
// Crazyflie 2.x 6-DOF RK4 rigid-body quadrotor trained on multi-task Hover +
// FPV Ring Racing with 5% domain randomization! Edit constants or reward
// below & press Run / Ctrl+S / :w.
//
// Actions (4 continuous rotor throttle commands in [-1, +1]):
//   actions[environment_index*4 + 0..3] -> target RPM for rotors 0..3 (symmetric around hover)
//
// EnvState layout:
//   float_0..float_2             = position (x, y, z)
//   float_3..float_5             = velocity (vx, vy, vz)
//   float_6,float_7,extra_floats[0,1] = attitude quaternion (w, x, y, z)
//   extra_floats[2..4]           = body angular velocity omega (x, y, z)
//   extra_floats[5..8]           = motor RPMs[0..3]
//   extra_floats[9..11]          = target position (x, y, z)
//   extra_uints[0..2]            = target normal (bitcast f32)
//   extra_uints[3..6]            = previous_action[0..3] (4D continuous previous action)
//   extra_uints[7..15]           = randomized drone params (arm, mass, ixx, iyy, izz, k_thrust, k_drag, g, k_mot)
//   extra_uints[16..18]          = episode_return, task_score, task_perf
//   extra_uints[19..24]          = next_ring.position(3), next_ring.normal(3)
//   extra_uints[25..27]          = previous_position(3)
//   int_0 = episode_len  int_1 = task (0=HOVER, 1=RACE)  int_2 = rings_passed  int_3 = collisions
// =========================================================================

// --- Quick Tweaks ---
const DRONE_DOMAIN_RAND: f32  = 0.05;    // +/- 5% physical parameter randomization
const DRONE_HOVER_PROB: f32   = 0.43294; // Fraction of episodes spawned as HOVER vs RACE
const DRONE_MAX_RPM: f32      = 21702.0; // Max Crazyflie motor RPM
const DRONE_RING_RADIUS: f32  = 0.45;    // Pass-through ring radius (m)
const DRONE_SPIN_PENALTY: f32 = 0.002;   // Angular velocity regularization weight
const DRONE_RK4_TIMESTEP: f32 = 0.002;   // RK4 substep dt (500 Hz physics, 5 substeps = 100 Hz control)

// --- Reward Function (edit here for live reward-shaping demos!) ---
fn drone_compute_reward(
    is_race_task: bool,
    hover_quality: f32,
    distance_progress: f32,
    passed_ring: bool,
    omega_norm: f32,
    action: vec4<f32>,
    previous_action: vec4<f32>,
) -> f32 {
    var reward = 0.0;
    if (!is_race_task) {
        // TASK_HOVER: approach target & hold steady
        reward = 0.154869527 * hover_quality + 0.676495731 * distance_progress;
    } else {
        // TASK_RACE: fly forward through ring plane (+1.0 per ring)
        reward = 0.947621644 * distance_progress + select(0.0, 1.0, passed_ring);
    }
    reward = reward - DRONE_SPIN_PENALTY * omega_norm;
    return reward;
}

// --- Bitcast & Quaternion Math Helpers ---
fn drone_get_f32(state: ptr<function, EnvState>, slot_index: u32) -> f32 {
    return bitcast<f32>((*state).extra_uints[slot_index]);
}

fn drone_set_f32(state: ptr<function, EnvState>, slot_index: u32, float_value: f32) {
    (*state).extra_uints[slot_index] = bitcast<u32>(float_value);
}

fn drone_rand_range(state: ptr<function, EnvState>, low_value: f32, high_value: f32) -> f32 {
    (*state).random_state = xorshift32((*state).random_state);
    return low_value + random_float((*state).random_state) * (high_value - low_value);
}

fn drone_safe_tanh(value: f32) -> f32 {
    return tanh(clamp(value, -15.0, 15.0));
}

fn drone_quaternion_multiply(quaternion_a: vec4<f32>, quaternion_b: vec4<f32>) -> vec4<f32> {
    // Quaternion convention: vec4 = (w, x, y, z)
    return vec4<f32>(
        quaternion_a.x * quaternion_b.x - quaternion_a.y * quaternion_b.y - quaternion_a.z * quaternion_b.z - quaternion_a.w * quaternion_b.w,
        quaternion_a.x * quaternion_b.y + quaternion_a.y * quaternion_b.x + quaternion_a.z * quaternion_b.w - quaternion_a.w * quaternion_b.z,
        quaternion_a.x * quaternion_b.z - quaternion_a.y * quaternion_b.w + quaternion_a.z * quaternion_b.x + quaternion_a.w * quaternion_b.y,
        quaternion_a.x * quaternion_b.w + quaternion_a.y * quaternion_b.z - quaternion_a.z * quaternion_b.y + quaternion_a.w * quaternion_b.x
    );
}

fn drone_quaternion_rotate(quaternion: vec4<f32>, vec_in: vec3<f32>) -> vec3<f32> {
    let pure_quaternion = vec4<f32>(0.0, vec_in.x, vec_in.y, vec_in.z);
    let left_prod = drone_quaternion_multiply(quaternion, pure_quaternion);
    let quaternion_conjugate = vec4<f32>(quaternion.x, -quaternion.y, -quaternion.z, -quaternion.w);
    let rotated = drone_quaternion_multiply(left_prod, quaternion_conjugate);
    return vec3<f32>(rotated.y, rotated.z, rotated.w);
}

fn drone_quaternion_normalize(quaternion: vec4<f32>) -> vec4<f32> {
    let norm_value = sqrt(dot(quaternion, quaternion));
    if (!(norm_value > 1e-8)) { return vec4<f32>(1.0, 0.0, 0.0, 0.0); }
    return quaternion / norm_value;
}

fn drone_hover_quality(distance: f32, speed: f32, omega_norm: f32) -> f32 {
    let scaled_distance = distance / 0.01;
    let scaled_speed = speed / 0.01;
    let scaled_omega = omega_norm / 0.01;
    let penalty = 0.7 * scaled_distance + 0.15 * scaled_speed + 0.15 * scaled_omega;
    return 1.0 / (1.0 + 0.05 * penalty);
}

fn drone_random_ball_offset(state: ptr<function, EnvState>, radius: f32) -> vec3<f32> {
    let random_unit = drone_rand_range(state, 0.0, 1.0);
    let rand_v = drone_rand_range(state, 0.0, 1.0);
    let unit_z = 2.0 * rand_v - 1.0;
    let azimuth = 2.0 * PI * random_unit;
    let planar_radius = sqrt(max(0.0, 1.0 - unit_z * unit_z));
    let unit_direction = vec3<f32>(planar_radius * cos(azimuth), planar_radius * sin(azimuth), unit_z);
    let radial_unit = max(1e-7, drone_rand_range(state, 0.0, 1.0));
    let sample_radius = radius * pow(radial_unit, 1.0 / 3.0);
    return unit_direction * sample_radius;
}

fn drone_spawn_next_ring(state: ptr<function, EnvState>, previous_ring_position: vec3<f32>) -> vec3<f32> {
    let fallback_position = vec3<f32>(
        drone_rand_range(state, -8.5, 8.5),
        drone_rand_range(state, -8.5, 8.5),
        drone_rand_range(state, -3.5, 3.5),
    );
    for (var attempt = 0; attempt < 24; attempt = attempt + 1) {
        let candidate = vec3<f32>(
            drone_rand_range(state, -8.5, 8.5),
            drone_rand_range(state, -8.5, 8.5),
            drone_rand_range(state, -3.5, 3.5),
        );
        let spacing = length(candidate - previous_ring_position);
        if (spacing >= 2.5 && spacing <= 8.0) { return candidate; }
    }
    return fallback_position;
}

// --- Reset (Domain-Randomized Crazyflie + Hover or Ring Race Task) ---
fn drone_reset_state(state: ptr<function, EnvState>) {
    let rand_frac = DRONE_DOMAIN_RAND;
    let arm_length = 0.0396 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let mass = 0.027 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let inertia_x = 3.85e-6 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let inertia_y = 3.85e-6 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let inertia_z = 5.9675e-6 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let thrust_coefficient = 3.16e-10 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let drag_coefficient = 0.005964552 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);
    let gravity = 9.81 * drone_rand_range(state, 0.99, 1.01);
    let motor_tau = 0.15 * drone_rand_range(state, 1.0 - rand_frac, 1.0 + rand_frac);

    drone_set_f32(state, 7u, arm_length);
    drone_set_f32(state, 8u, mass);
    drone_set_f32(state, 9u, inertia_x);
    drone_set_f32(state, 10u, inertia_y);
    drone_set_f32(state, 11u, inertia_z);
    drone_set_f32(state, 12u, thrust_coefficient);
    drone_set_f32(state, 13u, drag_coefficient);
    drone_set_f32(state, 14u, gravity);
    drone_set_f32(state, 15u, motor_tau);

    // Initialize rotors spinning at exact hover RPM
    let hover_rpm = sqrt((mass * gravity) / (4.0 * thrust_coefficient));
    (*state).float_3 = 0.0; (*state).float_4 = 0.0; (*state).float_5 = 0.0; // velocity
    (*state).float_6 = 1.0; (*state).float_7 = 0.0; (*state).extra_floats[0] = 0.0; (*state).extra_floats[1] = 0.0; // identity quaternion
    (*state).extra_floats[2] = 0.0; (*state).extra_floats[3] = 0.0; (*state).extra_floats[4] = 0.0; // omega
    (*state).extra_floats[5] = hover_rpm; (*state).extra_floats[6] = hover_rpm;
    (*state).extra_floats[7] = hover_rpm; (*state).extra_floats[8] = hover_rpm;
    for (var action_slot = 3u; action_slot < 7u; action_slot = action_slot + 1u) {
        drone_set_f32(state, action_slot, 0.0);
    }
    (*state).previous_action = 0.0;
    drone_set_f32(state, 16u, 0.0); // episode_return
    (*state).int_0 = 0; // episode_len
    (*state).int_2 = 0; // rings_passed
    (*state).int_3 = 0; // collisions

    // Sample task: HOVER (~43.3%) or FPV RING RACE (~56.7%)
    let task_roll = drone_rand_range(state, 0.0, 1.0);
    if (task_roll < DRONE_HOVER_PROB) {
        (*state).int_1 = 0; // TASK_HOVER
        let target_position = vec3<f32>(
            drone_rand_range(state, -9.0, 9.0),
            drone_rand_range(state, -9.0, 9.0),
            drone_rand_range(state, -4.0, 4.0),
        );
        (*state).extra_floats[9] = target_position.x;
        (*state).extra_floats[10] = target_position.y;
        (*state).extra_floats[11] = target_position.z;
        drone_set_f32(state, 0u, 0.0); drone_set_f32(state, 1u, 0.0); drone_set_f32(state, 2u, 0.0);
        drone_set_f32(state, 19u, 0.0); drone_set_f32(state, 20u, 0.0); drone_set_f32(state, 21u, 0.0);
        drone_set_f32(state, 22u, 0.0); drone_set_f32(state, 23u, 0.0); drone_set_f32(state, 24u, 0.0);
        let spawn_position = target_position + drone_random_ball_offset(state, 5.0);
        (*state).float_0 = clamp(spawn_position.x, -9.0, 9.0);
        (*state).float_1 = clamp(spawn_position.y, -9.0, 9.0);
        (*state).float_2 = clamp(spawn_position.z, -4.0, 4.0);
        let initial_distance = length(target_position - vec3<f32>((*state).float_0, (*state).float_1, (*state).float_2));
        drone_set_f32(state, 17u, 0.0);
        drone_set_f32(state, 18u, drone_hover_quality(initial_distance, 0.0, 0.0));
    } else {
        (*state).int_1 = 1; // TASK_RACE
        let ring_0 = vec3<f32>(
            drone_rand_range(state, -7.0, 7.0),
            drone_rand_range(state, -7.0, 7.0),
            drone_rand_range(state, -3.0, 3.0),
        );
        let ring_1 = drone_spawn_next_ring(state, ring_0);
        let delta_01 = ring_1 - ring_0;
        let length_01 = length(delta_01);
        let normal_0 = select(vec3<f32>(1.0, 0.0, 0.0), delta_01 / length_01, length_01 > 1e-6);
        let ring_2 = drone_spawn_next_ring(state, ring_1);
        let delta_12 = ring_2 - ring_1;
        let length_12 = length(delta_12);
        let normal_1 = select(normal_0, delta_12 / length_12, length_12 > 1e-6);

        (*state).extra_floats[9] = ring_0.x;
        (*state).extra_floats[10] = ring_0.y;
        (*state).extra_floats[11] = ring_0.z;
        drone_set_f32(state, 0u, normal_0.x); drone_set_f32(state, 1u, normal_0.y); drone_set_f32(state, 2u, normal_0.z);
        drone_set_f32(state, 19u, ring_1.x); drone_set_f32(state, 20u, ring_1.y); drone_set_f32(state, 21u, ring_1.z);
        drone_set_f32(state, 22u, normal_1.x); drone_set_f32(state, 23u, normal_1.y); drone_set_f32(state, 24u, normal_1.z);

        let approach_back = drone_rand_range(state, 1.0, 3.0);
        let jitter_vec = vec3<f32>(
            drone_rand_range(state, -0.3, 0.3),
            drone_rand_range(state, -0.3, 0.3),
            drone_rand_range(state, -0.3, 0.3),
        );
        let spawn_position = ring_0 - normal_0 * approach_back + jitter_vec;
        (*state).float_0 = clamp(spawn_position.x, -9.0, 9.0);
        (*state).float_1 = clamp(spawn_position.y, -9.0, 9.0);
        (*state).float_2 = clamp(spawn_position.z, -4.0, 4.0);
        drone_set_f32(state, 17u, 0.0);
        drone_set_f32(state, 18u, 0.0);
    }
    drone_set_f32(state, 25u, (*state).float_0);
    drone_set_f32(state, 26u, (*state).float_1);
    drone_set_f32(state, 27u, (*state).float_2);
}

// --- Observations (23 body-frame floats: velocity, omega, gravity, fwd, coarse+fine target, ring normal, task) ---
fn drone_write_observations(environment_index: u32, state: ptr<function, EnvState>) {
    let observation_offset = environment_index * 23u;
    let quaternion = vec4<f32>((*state).float_6, (*state).float_7, (*state).extra_floats[0], (*state).extra_floats[1]);
    let quaternion_inverse = vec4<f32>(quaternion.x, -quaternion.y, -quaternion.z, -quaternion.w);
    let position = vec3<f32>((*state).float_0, (*state).float_1, (*state).float_2);
    let velocity = vec3<f32>((*state).float_3, (*state).float_4, (*state).float_5);
    let omega = vec3<f32>((*state).extra_floats[2], (*state).extra_floats[3], (*state).extra_floats[4]);
    let target_position = vec3<f32>((*state).extra_floats[9], (*state).extra_floats[10], (*state).extra_floats[11]);
    let target_normal = vec3<f32>(drone_get_f32(state, 0u), drone_get_f32(state, 1u), drone_get_f32(state, 2u));

    let velocity_body = drone_quaternion_rotate(quaternion_inverse, velocity);
    let to_target = drone_quaternion_rotate(quaternion_inverse, target_position - position);
    let velocity_scale = 20.0 * 1.7320508;
    observations[observation_offset + 0u] = velocity_body.x / velocity_scale;
    observations[observation_offset + 1u] = velocity_body.y / velocity_scale;
    observations[observation_offset + 2u] = velocity_body.z / velocity_scale;

    observations[observation_offset + 3u] = omega.x / 20.0;
    observations[observation_offset + 4u] = omega.y / 20.0;
    observations[observation_offset + 5u] = omega.z / 20.0;

    let down_body = drone_quaternion_rotate(quaternion_inverse, vec3<f32>(0.0, 0.0, -1.0));
    observations[observation_offset + 6u] = down_body.x;
    observations[observation_offset + 7u] = down_body.y;
    observations[observation_offset + 8u] = down_body.z;

    let forward_body = drone_quaternion_rotate(quaternion_inverse, vec3<f32>(1.0, 0.0, 0.0));
    observations[observation_offset + 9u] = forward_body.x;
    observations[observation_offset + 10u] = forward_body.y;
    observations[observation_offset + 11u] = forward_body.z;

    // Multi-scale tanh encoding of relative target position (long-range + precision)
    observations[observation_offset + 12u] = drone_safe_tanh(to_target.x * 0.1);
    observations[observation_offset + 13u] = drone_safe_tanh(to_target.y * 0.1);
    observations[observation_offset + 14u] = drone_safe_tanh(to_target.z * 0.1);

    observations[observation_offset + 15u] = drone_safe_tanh(to_target.x * 10.0);
    observations[observation_offset + 16u] = drone_safe_tanh(to_target.y * 10.0);
    observations[observation_offset + 17u] = drone_safe_tanh(to_target.z * 10.0);

    let normal_body = drone_quaternion_rotate(quaternion_inverse, target_normal);
    observations[observation_offset + 18u] = normal_body.x;
    observations[observation_offset + 19u] = normal_body.y;
    observations[observation_offset + 20u] = normal_body.z;

    let is_race_task = ((*state).int_1 == 1);
    observations[observation_offset + 21u] = select(1.0, 0.0, is_race_task);
    observations[observation_offset + 22u] = select(0.0, 1.0, is_race_task);
}

// --- 6-DOF Rigid-Body Quadrotor RK4 Dynamics ---
struct DroneBodyState {
    position: vec3<f32>,
    velocity: vec3<f32>,
    quaternion: vec4<f32>,
    omega: vec3<f32>,
    rpms: vec4<f32>,
};

struct DroneDerivatives {
    velocity: vec3<f32>,
    velocity_dot: vec3<f32>,
    quaternion_dot: vec4<f32>,
    omega_dot: vec3<f32>,
    rpm_dot: vec4<f32>,
};

fn drone_compute_derivatives(
    body: DroneBodyState,
    target_rpms: vec4<f32>,
    arm_length: f32,
    mass: f32,
    inertia_x: f32,
    inertia_y: f32,
    inertia_z: f32,
    thrust_coefficient: f32,
    drag_coefficient: f32,
    gravity: f32,
    inverse_motor_time_constant: f32,
) -> DroneDerivatives {
    var deriv: DroneDerivatives;
    // First-order motor lag & quadratic rotor thrust T_i = thrust_coefficient * rpm_i^2
    deriv.rpm_dot = (target_rpms - body.rpms) * inverse_motor_time_constant;
    let clamped_rpms = max(body.rpms, vec4<f32>(0.0));
    let rotor_thrusts = clamped_rpms * clamped_rpms * thrust_coefficient;
    let total_thrust = rotor_thrusts.x + rotor_thrusts.y + rotor_thrusts.z + rotor_thrusts.w;
    let quaternion = body.quaternion;
    // Rotate body-frame +Z thrust vector into world frame via quaternion
    let world_thrust = vec3<f32>(
        total_thrust * 2.0 * (quaternion.y * quaternion.w + quaternion.x * quaternion.z),
        total_thrust * 2.0 * (quaternion.z * quaternion.w - quaternion.x * quaternion.y),
        total_thrust * (quaternion.x * quaternion.x - quaternion.y * quaternion.y - quaternion.z * quaternion.z + quaternion.w * quaternion.w)
    );
    let inverse_mass = 1.0 / mass;
    deriv.velocity = body.velocity;
    deriv.velocity_dot = vec3<f32>(world_thrust.x * inverse_mass, world_thrust.y * inverse_mass, world_thrust.z * inverse_mass - gravity);
    let omega_quaternion = vec4<f32>(0.0, body.omega.x, body.omega.y, body.omega.z);
    deriv.quaternion_dot = drone_quaternion_multiply(quaternion, omega_quaternion) * 0.5;

    // X-config roll/pitch/yaw motor torques + Euler gyroscopic coupling
    let arm_diag = arm_length * 0.70710678;
    let prop_torque = vec3<f32>(
        arm_diag * ((rotor_thrusts.z + rotor_thrusts.w) - (rotor_thrusts.x + rotor_thrusts.y)),
        arm_diag * ((rotor_thrusts.y + rotor_thrusts.z) - (rotor_thrusts.x + rotor_thrusts.w)),
        drag_coefficient * (-rotor_thrusts.x + rotor_thrusts.y - rotor_thrusts.z + rotor_thrusts.w)
    );
    let gyro_torque = vec3<f32>(
        (inertia_y - inertia_z) * body.omega.y * body.omega.z,
        (inertia_z - inertia_x) * body.omega.z * body.omega.x,
        (inertia_x - inertia_y) * body.omega.x * body.omega.y
    );
    deriv.omega_dot = vec3<f32>(
        (prop_torque.x + gyro_torque.x) / inertia_x,
        (prop_torque.y + gyro_torque.y) / inertia_y,
        (prop_torque.z + gyro_torque.z) / inertia_z,
    );
    return deriv;
}

fn drone_advance_state(body: DroneBodyState, deriv: DroneDerivatives, step_delta_time: f32) -> DroneBodyState {
    var next_body: DroneBodyState;
    next_body.position = body.position + deriv.velocity * step_delta_time;
    next_body.velocity = body.velocity + deriv.velocity_dot * step_delta_time;
    next_body.quaternion = drone_quaternion_normalize(body.quaternion + deriv.quaternion_dot * step_delta_time);
    next_body.omega = body.omega + deriv.omega_dot * step_delta_time;
    next_body.rpms = body.rpms + deriv.rpm_dot * step_delta_time;
    return next_body;
}

// --- Control Step, Rewards & Ring Crossing ---
fn drone_step_environment(environment_index: u32, state: ptr<function, EnvState>) {
    // 1. Read previous 4D action and clamp current 4D rotor throttle commands to [-1, 1] (NaN-safe)
    let previous_action = vec4<f32>(
        drone_get_f32(state, 3u),
        drone_get_f32(state, 4u),
        drone_get_f32(state, 5u),
        drone_get_f32(state, 6u),
    );
    let raw_0 = actions[environment_index * 4u + 0u];
    let raw_1 = actions[environment_index * 4u + 1u];
    let raw_2 = actions[environment_index * 4u + 2u];
    let raw_3 = actions[environment_index * 4u + 3u];
    let action = vec4<f32>(
        clamp(select(0.0, raw_0, raw_0 == raw_0), -1.0, 1.0),
        clamp(select(0.0, raw_1, raw_1 == raw_1), -1.0, 1.0),
        clamp(select(0.0, raw_2, raw_2 == raw_2), -1.0, 1.0),
        clamp(select(0.0, raw_3, raw_3 == raw_3), -1.0, 1.0),
    );

    let previous_position = vec3<f32>((*state).float_0, (*state).float_1, (*state).float_2);
    drone_set_f32(state, 25u, previous_position.x);
    drone_set_f32(state, 26u, previous_position.y);
    drone_set_f32(state, 27u, previous_position.z);

    let arm_length = drone_get_f32(state, 7u);
    let mass = drone_get_f32(state, 8u);
    let inertia_x = drone_get_f32(state, 9u);
    let inertia_y = drone_get_f32(state, 10u);
    let inertia_z = drone_get_f32(state, 11u);
    let thrust_coefficient = drone_get_f32(state, 12u);
    let drag_coefficient = drone_get_f32(state, 13u);
    let gravity = drone_get_f32(state, 14u);
    let inverse_motor_time_constant = 1.0 / drone_get_f32(state, 15u);

    // Map [-1, 1] actions symmetrically around hover RPM
    let max_rpm = DRONE_MAX_RPM;
    let hover_rpm = sqrt((mass * gravity) / (4.0 * thrust_coefficient));
    let min_rpm = clamp(2.0 * hover_rpm - max_rpm, 0.0, max_rpm);
    let target_rpms = vec4<f32>(
        min_rpm + ((action.x + 1.0) * 0.5) * (max_rpm - min_rpm),
        min_rpm + ((action.y + 1.0) * 0.5) * (max_rpm - min_rpm),
        min_rpm + ((action.z + 1.0) * 0.5) * (max_rpm - min_rpm),
        min_rpm + ((action.w + 1.0) * 0.5) * (max_rpm - min_rpm),
    );

    var body: DroneBodyState;
    body.position = previous_position;
    body.velocity = vec3<f32>((*state).float_3, (*state).float_4, (*state).float_5);
    body.quaternion = vec4<f32>((*state).float_6, (*state).float_7, (*state).extra_floats[0], (*state).extra_floats[1]);
    body.omega = vec3<f32>((*state).extra_floats[2], (*state).extra_floats[3], (*state).extra_floats[4]);
    body.rpms = vec4<f32>((*state).extra_floats[5], (*state).extra_floats[6], (*state).extra_floats[7], (*state).extra_floats[8]);

    // 2. Integrate 5 RK4 substeps at 500 Hz (10ms per RL control step)
    let step_delta_time = DRONE_RK4_TIMESTEP;
    let step_delta_time_sixth = step_delta_time / 6.0;
    for (var substep = 0; substep < 5; substep = substep + 1) {
        let rk1 = drone_compute_derivatives(body, target_rpms, arm_length, mass, inertia_x, inertia_y, inertia_z, thrust_coefficient, drag_coefficient, gravity, inverse_motor_time_constant);
        let mid1 = drone_advance_state(body, rk1, step_delta_time * 0.5);
        let rk2 = drone_compute_derivatives(mid1, target_rpms, arm_length, mass, inertia_x, inertia_y, inertia_z, thrust_coefficient, drag_coefficient, gravity, inverse_motor_time_constant);
        let mid2 = drone_advance_state(body, rk2, step_delta_time * 0.5);
        let rk3 = drone_compute_derivatives(mid2, target_rpms, arm_length, mass, inertia_x, inertia_y, inertia_z, thrust_coefficient, drag_coefficient, gravity, inverse_motor_time_constant);
        let end_pred = drone_advance_state(body, rk3, step_delta_time);
        let rk4 = drone_compute_derivatives(end_pred, target_rpms, arm_length, mass, inertia_x, inertia_y, inertia_z, thrust_coefficient, drag_coefficient, gravity, inverse_motor_time_constant);

        body.position = body.position + (rk1.velocity + 2.0 * rk2.velocity + 2.0 * rk3.velocity + rk4.velocity) * step_delta_time_sixth;
        body.velocity = clamp(body.velocity + (rk1.velocity_dot + 2.0 * rk2.velocity_dot + 2.0 * rk3.velocity_dot + rk4.velocity_dot) * step_delta_time_sixth, vec3<f32>(-20.0), vec3<f32>(20.0));
        body.quaternion = drone_quaternion_normalize(body.quaternion + (rk1.quaternion_dot + 2.0 * rk2.quaternion_dot + 2.0 * rk3.quaternion_dot + rk4.quaternion_dot) * step_delta_time_sixth);
        body.omega = clamp(body.omega + (rk1.omega_dot + 2.0 * rk2.omega_dot + 2.0 * rk3.omega_dot + rk4.omega_dot) * step_delta_time_sixth, vec3<f32>(-20.0), vec3<f32>(20.0));
        body.rpms = clamp(body.rpms + (rk1.rpm_dot + 2.0 * rk2.rpm_dot + 2.0 * rk3.rpm_dot + rk4.rpm_dot) * step_delta_time_sixth, vec4<f32>(0.0), vec4<f32>(max_rpm));
    }

    (*state).float_0 = body.position.x; (*state).float_1 = body.position.y; (*state).float_2 = body.position.z;
    (*state).float_3 = body.velocity.x; (*state).float_4 = body.velocity.y; (*state).float_5 = body.velocity.z;
    (*state).float_6 = body.quaternion.x; (*state).float_7 = body.quaternion.y;
    (*state).extra_floats[0] = body.quaternion.z; (*state).extra_floats[1] = body.quaternion.w;
    (*state).extra_floats[2] = body.omega.x; (*state).extra_floats[3] = body.omega.y; (*state).extra_floats[4] = body.omega.z;
    (*state).extra_floats[5] = body.rpms.x; (*state).extra_floats[6] = body.rpms.y;
    (*state).extra_floats[7] = body.rpms.z; (*state).extra_floats[8] = body.rpms.w;

    (*state).int_0 = (*state).int_0 + 1;
    let target_position = vec3<f32>((*state).extra_floats[9], (*state).extra_floats[10], (*state).extra_floats[11]);
    let distance = length(target_position - body.position);
    let previous_distance = length(target_position - previous_position);
    let distance_progress = previous_distance - distance;
    let speed = length(body.velocity);
    let omega_norm = length(body.omega);

    // 3. Task-specific state updates & termination (HOVER vs FPV RING RACE)
    let is_race_task = ((*state).int_1 == 1);
    var hover_quality = 0.0;
    var passed_ring = false;
    var episode_done = false;
    if (!is_race_task) {
        hover_quality = drone_hover_quality(distance, speed, omega_norm);
        drone_set_f32(state, 17u, drone_get_f32(state, 17u) + hover_quality);
        drone_set_f32(state, 18u, 0.98 * drone_get_f32(state, 18u) + 0.02 * hover_quality);
        episode_done = (distance > 6.0) || ((*state).int_0 >= 1024);
    } else {
        let target_normal = vec3<f32>(drone_get_f32(state, 0u), drone_get_f32(state, 1u), drone_get_f32(state, 2u));
        let previous_signed_distance = dot(previous_position - target_position, target_normal);
        let curr_signed = dot(body.position - target_position, target_normal);
        let crossed_forward = (previous_signed_distance < 0.0 && curr_signed > 0.0);
        let crossed_backward = (previous_signed_distance > 0.0 && curr_signed < 0.0);
        if (crossed_forward || crossed_backward) {
            let move_vec = body.position - previous_position;
            let proj_denom = dot(target_normal, move_vec);
            if (abs(proj_denom) >= 1e-9) {
                let hit_frac = -previous_signed_distance / proj_denom;
                let hit_point = previous_position + move_vec * hit_frac;
                let ring_offset = length(hit_point - target_position);
                if (ring_offset < DRONE_RING_RADIUS && crossed_forward) {
                    (*state).int_2 = (*state).int_2 + 1;
                    passed_ring = true;
                    // Promote next ring & spawn a fresh subsequent ring
                    let next_ring = vec3<f32>(drone_get_f32(state, 19u), drone_get_f32(state, 20u), drone_get_f32(state, 21u));
                    let next_normal = vec3<f32>(drone_get_f32(state, 22u), drone_get_f32(state, 23u), drone_get_f32(state, 24u));
                    (*state).extra_floats[9] = next_ring.x;
                    (*state).extra_floats[10] = next_ring.y;
                    (*state).extra_floats[11] = next_ring.z;
                    drone_set_f32(state, 0u, next_normal.x);
                    drone_set_f32(state, 1u, next_normal.y);
                    drone_set_f32(state, 2u, next_normal.z);
                    let spawned_ring = drone_spawn_next_ring(state, next_ring);
                    let next_delta = spawned_ring - next_ring;
                    let next_length = length(next_delta);
                    let spawned_normal = select(next_normal, next_delta / next_length, next_length > 1e-6);
                    drone_set_f32(state, 19u, spawned_ring.x);
                    drone_set_f32(state, 20u, spawned_ring.y);
                    drone_set_f32(state, 21u, spawned_ring.z);
                    drone_set_f32(state, 22u, spawned_normal.x);
                    drone_set_f32(state, 23u, spawned_normal.y);
                    drone_set_f32(state, 24u, spawned_normal.z);
                } else if (ring_offset < 0.55) {
                    (*state).int_3 = (*state).int_3 + 1;
                }
            }
        }
        let out_of_bounds = abs(body.position.x) > 20.0 || abs(body.position.y) > 20.0 || abs(body.position.z) > 10.0;
        episode_done = out_of_bounds || ((*state).int_0 >= 2048);
    }

    let step_reward = drone_compute_reward(
        is_race_task,
        hover_quality,
        distance_progress,
        passed_ring,
        omega_norm,
        action,
        previous_action,
    );
    drone_set_f32(state, 3u, action.x);
    drone_set_f32(state, 4u, action.y);
    drone_set_f32(state, 5u, action.z);
    drone_set_f32(state, 6u, action.w);
    drone_set_f32(state, 16u, drone_get_f32(state, 16u) + step_reward);

    var terminal_flag = 0.0;
    if (episode_done) {
        terminal_flag = 1.0;
        if (!is_race_task) {
            (*state).log_score = (*state).log_score + drone_get_f32(state, 17u);
            (*state).log_performance = (*state).log_performance + drone_get_f32(state, 18u);
        } else {
            let rings_cleared = f32((*state).int_2);
            (*state).log_score = (*state).log_score + rings_cleared;
            (*state).log_performance = (*state).log_performance + min(rings_cleared / 10.0, 1.0);
        }
        (*state).log_length = (*state).log_length + f32((*state).int_0);
        (*state).log_count = (*state).log_count + 1.0;
        drone_reset_state(state);
    }

    rewards[environment_index] = step_reward;
    terminals[environment_index] = terminal_flag;
    drone_write_observations(environment_index, state);
}

// --- WebGPU Entry Points ---
@compute @workgroup_size(64, 1, 1)
fn env_reset(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state: EnvState;
    initialize_environment_base(&state, environment_index);
    drone_reset_state(&state);
    drone_write_observations(environment_index, &state);
    rewards[environment_index] = 0.0;
    terminals[environment_index] = 0.0;
    environments[environment_index] = state;
}

@compute @workgroup_size(64, 1, 1)
fn env_step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let environment_index = global_id.x;
    if (environment_index >= environment_params.batch_size) { return; }
    var state = environments[environment_index];
    drone_step_environment(environment_index, &state);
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
    draw_background(view_index, 0.03, 0.06, 0.09);

    // Top-down / isometric projection of drone (float_0..2) and target/ring (extra_floats[9..11])
    let target_x = 0.5 + clamp(state.extra_floats[9u] * 0.08, -0.42, 0.42);
    let target_y = 0.5 - clamp(state.extra_floats[11u] * 0.08 + state.extra_floats[10u] * 0.03, -0.42, 0.42);
    let drone_x = 0.5 + clamp(state.float_0 * 0.08, -0.42, 0.42);
    let drone_y = 0.5 - clamp(state.float_2 * 0.08 + state.float_1 * 0.03, -0.42, 0.42);

    draw_rect_outline(view_index, 0.06, 0.06, 0.88, 0.88, 0.14, 0.34, 0.40);
    draw_line(view_index, drone_x, drone_y, target_x, target_y, 0.20, 0.50, 0.55);
    draw_circle(view_index, target_x, target_y, 0.048, 0.98, 0.78, 0.22);
    draw_circle(view_index, target_x, target_y, 0.030, 0.03, 0.06, 0.09);
    // Quadrotor cross arms + body
    draw_line(view_index, drone_x - 0.04, drone_y - 0.03, drone_x + 0.04, drone_y + 0.03, 0.85, 0.94, 0.96);
    draw_line(view_index, drone_x - 0.04, drone_y + 0.03, drone_x + 0.04, drone_y - 0.03, 0.85, 0.94, 0.96);
    draw_circle(view_index, drone_x, drone_y, 0.022, 0.18, 0.95, 0.86);
}
