// Single-workgroup reduction over all batch_size environments' accumulated episode stats + rollout rewards
@group(0) @binding(5) var<storage, read_write> stats_out: array<f32>;
@group(0) @binding(7) var<storage, read> rollout_rewards: array<f32>;

var<workgroup> workgroup_stats: array<vec4<f32>, 256>;
var<workgroup> workgroup_reward_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn env_log_reduce(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let thread_id = local_id.x;
    var accumulator = vec4<f32>(0.0);
    var environment_index = thread_id;
    while (environment_index < environment_params.batch_size) {
        let completed_count = environments[environment_index].log_count;
        accumulator = accumulator + vec4<f32>(
            environments[environment_index].log_score,
            environments[environment_index].log_performance,
            environments[environment_index].log_length,
            completed_count,
        );
        if (completed_count > 0.0) {
            environments[environment_index].log_score = 0.0;
            environments[environment_index].log_performance = 0.0;
            environments[environment_index].log_length = 0.0;
            environments[environment_index].log_count = 0.0;
        }
        environment_index = environment_index + 256u;
    }
    workgroup_stats[thread_id] = accumulator;

    let reward_count = environment_params.padding_0;
    var reward_accumulator: f32 = 0.0;
    var reward_index = thread_id;
    while (reward_index < reward_count) {
        let sample_reward = rollout_rewards[reward_index];
        if (sample_reward == sample_reward && abs(sample_reward) < 1e20) {
            reward_accumulator = reward_accumulator + sample_reward;
        }
        reward_index = reward_index + 256u;
    }
    workgroup_reward_sum[thread_id] = reward_accumulator;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (thread_id < stride) {
            workgroup_stats[thread_id] = workgroup_stats[thread_id] + workgroup_stats[thread_id + stride];
            workgroup_reward_sum[thread_id] = workgroup_reward_sum[thread_id] + workgroup_reward_sum[thread_id + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (thread_id == 0u) {
        let totals = workgroup_stats[0u];
        stats_out[0u] = totals.x;
        stats_out[1u] = totals.y;
        stats_out[2u] = totals.z;
        stats_out[3u] = totals.w;
        stats_out[4u] = select(0.0, workgroup_reward_sum[0u] / f32(reward_count), reward_count > 0u);
    }
}

// Capture up to 16 view environments at step frame_index into a contiguous playback clip
// (dispatched only on clip-refresh epochs so 95%+ of epochs have zero extra work).
@group(0) @binding(6) var<storage, read_write> view_clip: array<EnvState>;

@compute @workgroup_size(16, 1, 1)
fn record_view_frame(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let view_index = global_id.x;
    if (view_index >= environment_params.batch_size) { return; }
    // environment_params.batch_size = num_view (<= 16), environment_params.environment_kind = frame_index
    view_clip[environment_params.environment_kind * environment_params.batch_size + view_index] = environments[view_index];
}
