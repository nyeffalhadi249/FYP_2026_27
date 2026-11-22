function [agent, stats] = run_rl_train(overrides)
%RUN_RL_TRAIN Train the end-to-end SAC controller (swing-up and balance).
%   Any field of overrides replaces the matching setting in dpc_rl_config.
%   Resumes from cfg.agent_file if it exists, otherwise from the newest
%   checkpoint in cfg.save_dir, otherwise starts a new agent.  Each call runs
%   up to cfg.max_episodes more episodes.  Delete both to start over.
%   Evaluate with run_rl_eval; animate with run_rl_swingup.
if nargin < 1, overrides = struct(); end
cfg = dpc_rl_config(overrides);
env = dpc_rl_env(cfg);

[agent, from] = load_latest(cfg);
if isempty(agent)
    agent = dpc_rl_agent(env, cfg);
    fprintf('new SAC agent\n');
else
    fprintf('resumed from %s (experience buffer: %d samples)\n', from, agent.ExperienceBuffer.Length);
end

if cfg.workers > 0 && isempty(gcp('nocreate'))
    cluster = parcluster('Processes');
    cluster.NumWorkers = cfg.workers;   % this object only; the saved profile is untouched
    parpool(cluster, cfg.workers);
end

if usejava('desktop'), plots = "training-progress"; else, plots = "none"; end
topts = rlTrainingOptions( ...
    MaxEpisodes=cfg.max_episodes, ...
    MaxStepsPerEpisode=round(cfg.T_ep/cfg.Ts), ...
    ScoreAveragingWindowLength=50, ...
    StopTrainingCriteria="EpisodeCount", StopTrainingValue=cfg.max_episodes, ...
    SaveAgentCriteria="EpisodeFrequency", SaveAgentValue=cfg.save_every, ...
    SaveAgentDirectory=cfg.save_dir, ...
    Verbose=true, Plots=plots, UseParallel=cfg.workers > 0);

stats = train(agent, env, topts);
buffer = agent.ExperienceBuffer;   % not saved with the agent, so keep it for resuming
save(cfg.agent_file, 'agent', 'stats', 'cfg', 'buffer', '-v7.3');
fprintf('saved %s\n', cfg.agent_file);
end

function [agent, from] = load_latest(cfg)
% Checkpoints in save_dir hold the agent only, so resuming from one starts
% with an empty experience buffer.
agent = [];  from = '';
if isfile(cfg.agent_file)
    s = load(cfg.agent_file, 'agent', 'buffer');  agent = s.agent;  from = cfg.agent_file;
    if isfield(s, 'buffer'), agent.ExperienceBuffer = s.buffer; end
    return
end
d = dir(fullfile(cfg.save_dir, 'Agent*.mat'));
if isempty(d), return; end
[~, i] = max([d.datenum]);
from = fullfile(d(i).folder, d(i).name);
s = load(from);  fn = fieldnames(s);
agent = s.(fn{find(contains(fn, 'agent', 'IgnoreCase', true), 1)});
end
