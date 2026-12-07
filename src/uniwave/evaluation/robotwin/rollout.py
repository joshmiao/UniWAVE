"""Native accepted-episode policy loop, independent of simulator dependencies."""


def evaluate_accepted_episode(task_env, model, eval_func, reset_func, *, skip_get_obs_within_replan=False):
    """Keep action rejection in the episode denominator; propagate infrastructure errors."""
    reset_func(model)
    while task_env.take_action_cnt < task_env.step_lim:
        need_obs=True
        if skip_get_obs_within_replan and hasattr(model,'should_request_observation'):
            need_obs=bool(model.should_request_observation())
        observation=task_env.get_obs() if need_obs else None
        try:
            eval_func(task_env,model,observation)
        except Exception as error:
            if getattr(error,'policy_failure',False) is not True:
                raise
            return False,dict(type=type(error).__name__,message=str(error))
        if task_env.eval_success:
            return True,None
    return False,None
