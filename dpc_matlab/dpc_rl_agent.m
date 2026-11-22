function agent = dpc_rl_agent(env, cfg)
%DPC_RL_AGENT Soft actor-critic agent with default networks (two hidden
% layers of cfg.hidden units, twin critics, tanh-squashed Gaussian actor).
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);
init = rlAgentInitializationOptions(NumHiddenUnit=cfg.hidden);

o = rlSACAgentOptions;
o.SampleTime             = cfg.Ts;
o.DiscountFactor         = cfg.gamma;
o.ExperienceBufferLength = cfg.buffer;
o.MiniBatchSize          = cfg.batch;
o.TargetSmoothFactor     = cfg.tau_target;
o.NumWarmStartSteps      = cfg.warm_start;
o.LearningFrequency      = cfg.learn_every;
o.MaxMiniBatchPerEpoch   = cfg.learn_batches;
o.NumEpoch               = 1;
o.ActorOptimizerOptions.LearnRate = cfg.lr;
for k = 1:numel(o.CriticOptimizerOptions)
    o.CriticOptimizerOptions(k).LearnRate = cfg.lr;
end
agent = rlSACAgent(obsInfo, actInfo, init, o);
end
