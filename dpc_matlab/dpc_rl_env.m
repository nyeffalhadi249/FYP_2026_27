function env = dpc_rl_env(cfg)
%DPC_RL_ENV Reinforcement Learning Toolbox environment for the cart double
% pendulum.  Action: F/F_max in [-1, 1], held for cfg.Ts.  Observation: see
% dpc_rl_obs.  Reward: see dpc_rl_step.
if nargin < 1, cfg = dpc_rl_config(); end
obsInfo = rlNumericSpec([9 1]);
obsInfo.Name = 'observations';
actInfo = rlNumericSpec([1 1], 'LowerLimit', -1, 'UpperLimit', 1);
actInfo.Name = 'force';
env = rlFunctionEnv(obsInfo, actInfo, ...
    @(a, st) dpc_rl_step(a, st, cfg), @() dpc_rl_reset(cfg));
end
