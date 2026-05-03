import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from pathlib import Path
from supersuit import color_reduction_v0, frame_stack_v1, resize_v1
from torch.distributions.categorical import Categorical
from pettingzoo.butterfly import pistonball_v6
from qwen_advisor import AdvisorConfig, QwenAdvisor

from model import *
from utils import *


def make_env(render_mode, max_cycles, frame_size, stack_size):
    env = make_env("human", max_cycles, frame_size, stack_size)
    return env


def make_global_obs(obs, num_agents, frame_size):
    global_obs = obs.reshape(1, -1, frame_size[0], frame_size[1])
    return global_obs.expand(num_agents, -1, -1, -1)


def tensor_stats(prefix, x):
    x = x.detach().float()
    return {
        f"{prefix}/mean": float(x.mean().item()),
        f"{prefix}/std": float(x.std(unbiased=False).item()),
        f"{prefix}/min": float(x.min().item()),
        f"{prefix}/max": float(x.max().item()),
    }


def save_policy_gif(agent, device, update, video_dir, max_cycles, frame_size, stack_size, num_agents):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("[VIDEO] imageio is not installed, skip gif export.")
        return None

    video_dir.mkdir(parents=True, exist_ok=True)
    gif_path = video_dir / f"update_{update:06d}.gif"
    eval_env = make_env("rgb_array", max_cycles, frame_size, stack_size)
    frames = []

    with torch.no_grad():
        next_obs, _ = eval_env.reset(seed=None)
        frame = eval_env.render()
        if frame is not None:
            frames.append(frame)

        for _ in range(max_cycles):
            obs = batchify_obs(next_obs, device)
            global_obs = make_global_obs(obs, num_agents, frame_size)
            actions, _, _, _ = agent.get_action_and_value(obs, global_obs)
            next_obs, _, terms, truncs, _ = eval_env.step(unbatchify(actions, eval_env))

            frame = eval_env.render()
            if frame is not None:
                frames.append(frame)

            if any(terms.values()) or any(truncs.values()):
                break

    eval_env.close()
    if not frames:
        print("[VIDEO] no frames captured, skip gif export.")
        return None

    imageio.mimsave(gif_path, frames, fps=30)
    return gif_path

if __name__ == "__main__":

    """ALGO PARAMS"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ent_coef = 0.03
    vf_coef = 0.1
    clip_coef = 0.1
    gamma = 0.99       # 鎶樻墸鍥犲瓙
    gae_lambda = 0.95  # <---銆愭柊澧炪€慓AE Lambda锛岄€氬父璁句负 0.95

    batch_size = 128
    stack_size = 4
    frame_size = (64, 64)
    max_cycles = 125
    total_episodes = 500 # 鎬诲洖鍚堟暟
    video_every_updates = 100
    video_dir = Path(__file__).resolve().parent / "video"
    # ===== Qwen Advisor =====
    advisor_cfg = AdvisorConfig(
        enabled=False,
        model="qwen2.5:3b",
        every_n_episodes=20,   # 姣?n 涓?episode 缁欎竴娆″缓璁?
        auto_apply=True,     # 鑷姩搴旂敤
    )
    advisor = QwenAdvisor(advisor_cfg)

    update_epochs = 4
    wandb.init(
        project="MAPPO_LLMs",
        name="MAPPO_experiment_1",
        config={
            "ent_coef": ent_coef,
            "vf_coef": vf_coef,
            "clip_coef": clip_coef,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "batch_size": batch_size,
            "stack_size": stack_size,
            "frame_size": frame_size,
            "max_cycles": max_cycles,
            "total_episodes": total_episodes,
            "update_epochs": update_epochs,
            "llm_advisor_enabled": advisor_cfg.enabled,
        },
    )
    wandb.define_metric("step/update")
    wandb.define_metric("*", step_metric="step/update")

    """ ENV SETUP """
    env = make_env("human", max_cycles, frame_size, stack_size)
    num_agents = len(env.possible_agents)
    num_actions = env.action_space(env.possible_agents[0]).n #瑙勫畾浜哸gent鍔ㄤ綔鐨勬暟閲?
    observation_size = env.observation_space(env.possible_agents[0]).shape #鑳界湅鍒扮殑鐢婚潰鏈夊澶?
    """ LEARNER SETUP """
    # 1. 绫诲悕瑕佸锛氭敼鎴愪綘瀹氫箟鐨?MAPPOAgent
    # 2. 鍙傛暟瑕佸叏锛氬繀椤讳紶鍏?num_agents锛岃繖鏄?MAPPO 鐨勬牳蹇?
    agent = MAPPOAgent(num_actions=num_actions, num_agents=num_agents, stack_size=stack_size).to(device)

    # 浼樺寲鍣ㄨ繖琛屼笉鐢ㄥ彉锛屽畠浼氳嚜鍔ㄦ壘鍒版柊缃戠粶閲岀殑鎵€鏈夊弬鏁?
    optimizer = optim.Adam(agent.parameters(), lr=1e-4, eps=1e-5)
    #optimizer锛氱敤浜庡湪 update 鏃舵洿鏂扮綉缁滐紙loss.backward() 鍚?optimizer.step()锛?
    global_step = 0 #鍒濆鍖栨€绘鏁拌鏁板櫒
    """ ALGO LOGIC: EPISODE STORAGE"""
    end_step = 0
    total_episodic_return = 0

    # 1. Actor 鐨勫皬鏈瓙 (瀛?4 甯? -> 淇濇寔涓嶅彉
    rb_obs = torch.zeros((max_cycles, num_agents, stack_size, *frame_size)).to(device)

    # 馃敟 2. [鏂板] Critic 鐨勫ぇ鏈瓙 (瀛?80 甯? 馃敟
    # 娉ㄦ剰缁村害锛歴tack_size * num_agents = 4 * 20 = 80
    rb_global_obs = torch.zeros((max_cycles, num_agents, stack_size * num_agents, *frame_size)).to(device)

    # 3. 鍏朵粬淇濇寔涓嶅彉
    rb_actions = torch.zeros((max_cycles, num_agents)).to(device)
    rb_logprobs = torch.zeros((max_cycles, num_agents)).to(device)
    rb_rewards = torch.zeros((max_cycles, num_agents)).to(device)
    rb_terms = torch.zeros((max_cycles, num_agents)).to(device) #缁堟淇″彿
    rb_values = torch.zeros((max_cycles, num_agents)).to(device)

    advisor_state = {
        "last_metrics": None,
        "history_return": [],  # 鍙€夛細鍋氭粦鍔ㄧ獥鍙ｈ秼鍔?
    }

    """ TRAINING LOGIC """
    for episode in range(total_episodes):
        # collect an episode
        with torch.no_grad():
            # collect observations and convert to batch of torch tensors
            next_obs, info = env.reset(seed=None)
            # reset the episodic returnR
            total_episodic_return = 0
            end_step = max_cycles#榛樿杩欎竴灞€max_cycles锛岄櫎闈炰腑閫攄one浜嗘墠浼氭敼鎴愬疄闄呮鏁?
            last_terms = {a: False for a in env.possible_agents}
            last_truncs = {a: False for a in env.possible_agents}

        for step in range(max_cycles):
            # each episode has num_steps
        # 1. 澶勭悊灞€閮ㄨ娴?(淇濇寔涓嶅彉)
            obs = batchify_obs(next_obs, device)
            global_step += 1

        # 馃敟 2. 鎷兼帴鍏ㄥ眬瑙傛祴 (Global State) 馃敟
            # 鍘熷 obs 褰㈢姸: [20, 4, 64, 64] (20浜猴紝姣忎汉4甯?
            # 鐩爣 global_obs 褰㈢姸: [20, 80, 64, 64] (20浜猴紝姣忎汉鐪?0甯х殑鍏ㄥ眬鍥?
            # 鎶?0浜虹殑缁村害灞曞钩锛屾嫾鎴愪竴寮犲帤搴︿负80鐨勫ぇ鍥?[1, 80, 64, 64]
            global_obs = make_global_obs(obs, num_agents, frame_size)
        #tips锛歟xpand涓嶄細鍗犵敤棰濆鍐呭瓨锛岃繖閲岄兘鍙細鎸囧悜鍚屼竴鍧楀唴瀛樺尯鍩燂紝repeat鎵嶄細鐪熺殑澶嶅埗

        # 3. 璁?Agent 鎬濊€?(娉ㄦ剰锛氳繖閲屼紶鍏ヤ簡涓や釜 obs锛?
            # Actor 鐪?obs锛孋ritic 鐪?global_obs
            actions, logprobs, _, values = agent.get_action_and_value(obs, global_obs)

            # execute the environment and log data
            next_obs, rewards, terms, truncs, infos = env.step(
                unbatchify(actions, env)#鎶婂姩浣滀粠 tensor 杞洖 dict 鏍煎紡锛屾墠鑳戒紶缁?env.step()
            )
            last_terms = terms
            last_truncs = truncs
            # add to episode storage
            rb_obs[step] = obs

         # 馃敟 4. [鏂板] 涓€瀹氳瀛樺叏灞€瑙傛祴锛侌煍?
            rb_global_obs[step] = global_obs
            rb_rewards[step] = batchify(rewards, device)
            rb_terms[step] = batchify(terms, device)
            rb_actions[step] = actions
            rb_logprobs[step] = logprobs.detach()
            rb_values[step] = values.flatten().detach()

            # compute episodic return
            total_episodic_return += rb_rewards[step].cpu().numpy().sum()

            # if we reach termination or truncation, end
            if any([terms[a] for a in terms]) or any([truncs[a] for a in truncs]):
                #termination鎸囩殑鏄皬鐞冩垚鍔熸帹杩囧幓or truncation杈惧埌鏈€澶ax_cycles
                end_step = step + 1
                break
        update = episode + 1
        #杩欓噷鐨別pisode鏄痻杞达紝episodic_return(total_episodic_return / num_agents)鏄痽杞达紝Charts/episodic_return鏄繖涓洸绾跨殑鍚嶅瓧


#寰€涓婃槸rollout闃舵锛屼笅闈㈡槸GAE鐨刢ompute闃舵


    # bootstrap value if not done
        with torch.no_grad(): # 璁＄畻鏈€鍚庝竴姝ョ殑 value锛岀敤浜?GAE
            last_value = agent.get_value(global_obs).flatten()
            rb_advantages = torch.zeros_like(rb_rewards).to(device)#鍒涘缓涓€涓?advantage buffer锛屽舰鐘跺拰 rb_rewards 瀹屽叏涓€鑷达紝骞舵斁鍒?device 涓?
            last_gaelam = torch.zeros((num_agents,), device=device)
            #涓轰粈涔堜粠鍚庡線鍓嶆帹锛氬湪褰撴椂鎯呭喌涓嬩笉鐭ラ亾杩欎竴姝ユ槸涓嶆槸濂界殑閫夋嫨锛屽彧鏈夋渶鍚庝粠buffet鎻愬彇鍑烘潵锛岀劧鍚庣湅鏈€鍚庣粨鏋滐紝鎱㈡參寰€鍓嶆帹涔嬪墠鐨勯€夋嫨鐨勫ソ鍧?

            for t in reversed(range(end_step)):
                if t == end_step - 1:
                    next_non_terminal = 1.0 - rb_terms[t]  # done鍙戠敓鍦╰杩欐
                    next_value = last_value#鍋囧琚玹runcation浜嗭紝铏界劧done浜嗕絾鍏跺疄鏄湁浠峰€肩殑锛屾墍浠alue涓嶈兘鐩存帴缃?锛岃鐢╟ritic棰勬祴鐨刲ast_value鏉ootstrap
                else:
                    next_non_terminal = 1.0 - rb_terms[t + 1]
                    next_value = rb_values[t + 1]

                delta = rb_rewards[t] + gamma * next_value * next_non_terminal - rb_values[t]#TD error
                last_gaelam = delta + gamma * gae_lambda * next_non_terminal * last_gaelam
                rb_advantages[t] = last_gaelam#store the advantage

            rb_returns = rb_advantages + rb_values #鎶奱dvantage鍜寁alue鍔犺捣鏉ュ緱鍒皉eturn锛屼綔涓篶ritic鐨勭洃鐫ｇ洰鏍?


#寰€涓婇兘鏄疓AE鐨勮绠楋紝涓嬮潰鏄寮忚繘鍏?PPO 鐨勬洿鏂伴樁娈典簡

        b_obs = torch.flatten(rb_obs[:end_step], start_dim=0, end_dim=1)
        #shape浠?max_cycles, num_agents, stack_size, 64, 64)鍙樻垚(max_cycles*num_agents, stack_size, 64, 64)锛屼篃灏辨槸鎶婂墠涓ょ淮灞曞钩锛屽緱鍒颁竴涓ぇ鎵规

        b_logprobs = torch.flatten(rb_logprobs[:end_step], start_dim=0, end_dim=1).detach()
        b_actions = torch.flatten(rb_actions[:end_step], start_dim=0, end_dim=1)
        b_returns = torch.flatten(rb_returns[:end_step], start_dim=0, end_dim=1)
        b_values = torch.flatten(rb_values[:end_step], start_dim=0, end_dim=1).detach()
        b_advantages = torch.flatten(rb_advantages[:end_step], start_dim=0, end_dim=1)
        b_global_obs = torch.flatten(rb_global_obs[:end_step], start_dim=0, end_dim=1)

        mb_losses, mb_v_losses, mb_pg_losses, mb_entropies, mb_kls, mb_clipfracs = [], [], [], [], [], []
        mb_ratio_means, mb_ratio_mins, mb_ratio_maxs = [], [], []

        # 1. 鍑嗗鍏ㄥ眬绱㈠紩
        b_index = np.arange(len(b_obs))#鐢熸垚涓€涓粠0鍒發en(b_obs)-1鐨勬暣鏁版暟缁勶紝浣滀负鍏ㄥ眬绱㈠紩锛屾柟渚垮悗闈㈡墦涔卞拰鍒嗘壒娆℃彁鍙栨暟鎹?len(b_obs) == end_step * num_agents
        # 2. 寮€濮嬫洿鏂板惊鐜?(Epoch)
        for repeat in range(update_epochs): # update_epochs琛ㄧず鍚屼竴鎵规暟鎹缁冪殑杞暟
            np.random.shuffle(b_index)
            for start in range(0, len(b_obs), batch_size):#range(0, N, 128) 浼氱敓鎴愶細0, 128, 256, 384
                end = start + batch_size
                batch_index = b_index[start:end]

                # 鍙?mini-batch
                mb_obs = b_obs[batch_index]
                mb_gobs = b_global_obs[batch_index]
                mb_actions = b_actions.long()[batch_index]
                mb_oldlog = b_logprobs[batch_index]
                mb_oldvalues = b_values[batch_index]
                mb_returns = b_returns[batch_index]
                mb_advs = b_advantages[batch_index]

                # forward
                _, newlogprob, entropy, value = agent.get_action_and_value(
                    mb_obs, mb_gobs, mb_actions
                )

                # ratio
                logratio = newlogprob - mb_oldlog
                ratio = logratio.exp()

                # normalize advantages
                mb_advs = (mb_advs - mb_advs.mean()) / (mb_advs.std() + 1e-8)

                # Policy loss (PPO clipped)
                pg_loss1 = -mb_advs * ratio
                pg_loss2 = -mb_advs * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()#min(x,y)=-max(-x,-y),loss=鈭?鎴戜滑鎯虫渶澶у寲鐨勪笢瑗?

                # Value loss (clipped value)
                value = value.flatten()#鎶妚alue浠庡舰鐘?batch_size, 1)鍙樻垚(batch_size,)浠ュ尮閰峬b_returns鐨勫舰鐘讹紝鏂逛究鍚庣画璁＄畻鎹熷け
                v_loss_unclipped = (value - mb_returns) ** 2
                v_clipped = mb_oldvalues + torch.clamp(value - mb_oldvalues, -clip_coef, clip_coef)
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()#杩欓噷鐢ㄤ簡鍔犲己鐨勭畻Loss_VF

                entropy_loss = entropy.mean()

                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)#姊害瑁佸壀锛岄槻姝㈡搴︾垎鐐革紝0.5鏄渶澶ц寖鏁帮紝瓒呰繃杩欎釜鑼冩暟鐨勬搴︿細琚缉鏀惧埌0.5
                optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfrac = (ratio.gt(1 + clip_coef) | ratio.lt(1 - clip_coef)).float().mean()
                    mb_kls.append(float(approx_kl.item()))
                    mb_clipfracs.append(float(clipfrac.item()))
                    mb_losses.append(float(loss.item()))
                    mb_v_losses.append(float(v_loss.item()))
                    mb_pg_losses.append(float(pg_loss.item()))
                    mb_entropies.append(float(entropy_loss.item()))
                    mb_ratio_means.append(float(ratio.mean().item()))
                    mb_ratio_mins.append(float(ratio.min().item()))
                    mb_ratio_maxs.append(float(ratio.max().item()))

        with torch.no_grad():
            _, _, _, new_v = agent.get_action_and_value(b_obs, b_global_obs, b_actions.long())

        y_pred = new_v.flatten().cpu().numpy()
        y_true = b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        mean_v_loss = float(np.mean(mb_v_losses)) if mb_v_losses else float("nan")
        mean_pg_loss = float(np.mean(mb_pg_losses)) if mb_pg_losses else float("nan")
        mean_total_loss = float(np.mean(mb_losses)) if mb_losses else float("nan")
        mean_entropy = float(np.mean(mb_entropies)) if mb_entropies else float("nan")
        mean_kl = float(np.mean(mb_kls)) if mb_kls else float("nan")
        mean_clipfrac = float(np.mean(mb_clipfracs)) if mb_clipfracs else float("nan")
        ratio_mean = float(np.mean(mb_ratio_means)) if mb_ratio_means else float("nan")
        ratio_min = float(np.min(mb_ratio_mins)) if mb_ratio_mins else float("nan")
        ratio_max = float(np.max(mb_ratio_maxs)) if mb_ratio_maxs else float("nan")

        # 鍦ㄦ墦鍗板墠锛屽缓璁姞涓€涓鏃堕棿鐨勭粺璁★紝鐪嬬湅璁粌蹇參
        print(f"Update Finished at Global Step: {global_step}") # 璁板綍鎬诲叡璺戜簡澶氬皯姝?
        print(f"Episodic Return: {total_episodic_return / num_agents:.2f}") # 淇濈暀涓や綅灏忔暟锛屾洿娓呮櫚
        print(f"Episode Length: {end_step}")
        print(f"Value Loss: {mean_v_loss:.4f}")
        print(f"Policy Loss: {mean_pg_loss:.4f}")
        print(f"Entropy: {mean_entropy:.4f}")
        print(f"Approx KL: {mean_kl:.4f}")
        print(f"Explained Variance: {explained_var:.3f}") # 鍐冲畾绯绘暟

        # 濡傛灉浣犳湁璁＄畻 fps (frames per second)锛屼篃寤鸿鎵撳嵃锛岀洃鎺х數鑴戣窇寰楀揩涓嶅揩
        # print(f"SPS: {int(global_step / (time.time() - start_time))}")
        print("\n" + "="*45 + "\n") # 鐢ㄦ洿鏄庢樉鐨勫垎鍓茬嚎

        raw_advantages = b_advantages.detach().float()
        norm_advantages = (raw_advantages - raw_advantages.mean()) / (raw_advantages.std(unbiased=False) + 1e-8)
        action_counts = torch.bincount(b_actions.long().detach().cpu(), minlength=num_actions).float()
        action_probs = action_counts / action_counts.sum().clamp_min(1.0)
        action_entropy_proxy = float(-(action_probs * (action_probs + 1e-8).log()).sum().item())
        termination_rate = float(np.mean([last_terms[a] for a in last_terms]))
        truncation_rate = float(np.mean([last_truncs[a] for a in last_truncs]))

        wandb_metrics = {
            "step/update": update,
            "step/env_steps": global_step,
            "train/mean_reward": float(total_episodic_return) / num_agents,
            "train/team_reward_mean": float(total_episodic_return),
            "train/episode_done_rate": max(termination_rate, truncation_rate),
            "train/termination_rate": termination_rate,
            "train/truncation_rate": truncation_rate,
            "exploration/random_action_rate": 0.0,
            "advantage/mean": float(norm_advantages.mean().item()),
            "advantage/std": float(norm_advantages.std(unbiased=False).item()),
            "advantage/min": float(norm_advantages.min().item()),
            "advantage/max": float(norm_advantages.max().item()),
            "advantage/raw_mean": float(raw_advantages.mean().item()),
            "advantage/raw_std": float(raw_advantages.std(unbiased=False).item()),
            "advantage/raw_min": float(raw_advantages.min().item()),
            "advantage/raw_max": float(raw_advantages.max().item()),
            "advantage/raw_positive_rate": float((raw_advantages > 0).float().mean().item()),
            "return/mean": float(b_returns.float().mean().item()),
            "return/std": float(b_returns.float().std(unbiased=False).item()),
            "loss/total": mean_total_loss,
            "loss/policy": mean_pg_loss,
            "loss/value": mean_v_loss,
            "ratio/mean": ratio_mean,
            "ratio/min": ratio_min,
            "ratio/max": ratio_max,
            "ratio/range": ratio_max - ratio_min,
            "action/action_0_ratio": float(action_probs[0].item()) if num_actions > 0 else 0.0,
            "action/action_1_ratio": float(action_probs[1].item()) if num_actions > 1 else 0.0,
            "action/action_2_ratio": float(action_probs[2].item()) if num_actions > 2 else 0.0,
            "action/entropy_proxy": action_entropy_proxy,
        }
        wandb_metrics.update(tensor_stats("value", b_values))

        if update % video_every_updates == 0:
            gif_path = save_policy_gif(
                agent, device, update, video_dir, max_cycles, frame_size, stack_size, num_agents
            )
            if gif_path is not None:
                wandb_metrics["video/policy_gif"] = wandb.Video(str(gif_path), format="gif")

        wandb.log(wandb_metrics)

        # ===== Call Qwen Advisor after each episode update =====
        current_lr = optimizer.param_groups[0]["lr"]
        metrics = {
            "episodic_return": float(total_episodic_return) / num_agents,  # 鎺ㄨ崘鐢ㄥ潎鍊兼洿绋冲畾
            "value_loss": mean_v_loss,
            "policy_loss": mean_pg_loss,
            "entropy": mean_entropy,
            "approx_kl": mean_kl,
            "clip_fraction": mean_clipfrac,
            "explained_variance": float(explained_var),

            # 褰撳墠瓒呭弬锛堣 advisor 鏈夆€滀笂涓嬫枃鈥濓級
            "lr": float(current_lr),
            "clip_coef": float(clip_coef),
            "ent_coef": float(ent_coef),
            "vf_coef": float(vf_coef),
            "update_epochs": int(update_epochs),
            "batch_size": int(batch_size),
            "gamma": float(gamma),
            "gae_lambda": float(gae_lambda),
        }
        prev = advisor_state["last_metrics"]
        if prev is not None:
            metrics["delta_return"] = metrics["episodic_return"] - prev["episodic_return"]
            metrics["delta_kl"] = metrics["approx_kl"] - prev["approx_kl"]
            metrics["delta_entropy"] = metrics["entropy"] - prev["entropy"]
            metrics["delta_clipfrac"] = metrics["clip_fraction"] - prev["clip_fraction"]
        else:
            metrics["delta_return"] = None
            metrics["delta_kl"] = None
            metrics["delta_entropy"] = None
            metrics["delta_clipfrac"] = None

        import json, hashlib

        s = json.dumps(metrics, sort_keys=True, ensure_ascii=False, allow_nan=False)
        print("[DBG] metrics_md5:", hashlib.md5(s.encode("utf-8")).hexdigest())
        print("[DBG] episodic_return, kl, clipfrac, entropy:",
              metrics["episodic_return"], metrics["approx_kl"], metrics["clip_fraction"], metrics["entropy"])

        rec = advisor.advise(episode, metrics)
        # last_metrics 寤鸿鍦?advisor 鐪熻Е鍙戞椂鎵嶆洿鏂帮紙濡傛灉 advise 涓嶈Е鍙戜細杩斿洖 None锛?
        if rec is not None:
            advisor_state["last_metrics"] = metrics.copy()

        if rec:
            print("[QWEN_ADVISOR] recommendation:", rec)

            if advisor_cfg.auto_apply:
                if rec.get("lr") is not None:
                    new_lr = float(rec["lr"])
                    for pg in optimizer.param_groups:
                        pg["lr"] = new_lr

                if rec.get("clip_coef") is not None:
                    clip_coef = float(rec["clip_coef"])

                if rec.get("ent_coef") is not None:
                    ent_coef = float(rec["ent_coef"])

                if rec.get("vf_coef") is not None:
                    vf_coef = float(rec["vf_coef"])

                if rec.get("update_epochs") is not None:
                    update_epochs = int(rec["update_epochs"])

                print("[QWEN_ADVISOR] applied ->",
                      {"lr": optimizer.param_groups[0]["lr"],
                       "clip_coef": clip_coef,
                       "ent_coef": ent_coef,
                       "vf_coef": vf_coef,
                       "update_epochs": update_epochs})

    env.close()
    wandb.finish()
