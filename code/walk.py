
import os, sys, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from stand import RobotDungThangBang, THU_MUC


class RobotDiBo(RobotDungThangBang):
    BIEN_DO = 0.4
    CHU_KY = 0.8
    VAN_TOC_MUC_TIEU = 0.5
    BIEN_DO_HONG = 0.3
    BIEN_DO_GOI = 0.6
    BIEN_DO_TAY = 0.3

    def __init__(self):
        self.t = 0.0
        super().__init__(co_day=False)
        so_quan_sat = len(self._quan_sat())
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(so_quan_sat,), dtype=np.float64)

    def _dong_ho(self):
        goc = 2 * np.pi * self.t / self.CHU_KY
        return np.array([np.sin(goc), np.cos(goc)])

    def _quan_sat(self):
        return np.concatenate([super()._quan_sat(), self._dong_ho()])

    def _dang_mau(self):
        """16 goc khop cua mot dang di "bang tay", dong bo voi dong ho nhip buoc.
        Trong nua chu ky sin>0: chan PHAI vung len truoc, chan TRAI tru va day ra sau.
        Nua con lai thi nguoc lai. Vi vay hai chan LUON luan phien va doi xung."""
        sin, cos = self._dong_ho()
        q = self.TU_THE_DUNG.copy()
        hong_t = -0.2 - self.BIEN_DO_HONG * cos
        hong_p = -0.2 + self.BIEN_DO_HONG * cos
        goi_t = 0.4 + self.BIEN_DO_GOI * max(0.0, -sin)
        goi_p = 0.4 + self.BIEN_DO_GOI * max(0.0, sin)
        q[1], q[2], q[3] = hong_t, goi_t, -(hong_t + goi_t)
        q[6], q[7], q[8] = hong_p, goi_p, -(hong_p + goi_p)
        q[10] = self.BIEN_DO_TAY * cos
        q[13] = -self.BIEN_DO_TAY * cos
        return q

    def _huong_mat(self):
        m = self.data.xmat[self.id_than]
        return np.arctan2(m[3], m[0])

    def _x_ban_chan(self):
        return np.array([self.data.geom_xpos[g][0] for g in self.id_ban_chan])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.np_random.uniform(0, self.CHU_KY)
        self.hanh_dong_truoc = np.zeros(self.model.nu)
        self.x_chan_cu = self._x_ban_chan()
        return self._quan_sat(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        mau = self._dang_mau()
        muc_tieu = mau + self.BIEN_DO * action
        self.data.ctrl[:] = np.clip(muc_tieu, self.ctrl_min, self.ctrl_max)
        for _ in range(self.BUOC_VAT_LY_MOI_LAN):
            mujoco.mj_step(self.model, self.data)
        self.t += self.dt

        z = self.data.qpos[2]
        y = self.data.qpos[1]
        vx, vy = self.data.qvel[0], self.data.qvel[1]
        huong_len = self._huong_len()
        huong_mat = self._huong_mat()
        cham = self._cham_dat()
        x_chan = self._x_ban_chan()
        v_chan = (x_chan - self.x_chan_cu) / self.dt
        self.x_chan_cu = x_chan

        thuong_toc_do = 2.0 * np.exp(-((vx - self.VAN_TOC_MUC_TIEU) ** 2) / 0.1)
        thuong_song = 0.5
        thuong_thang = 0.5 * huong_len

        thuong_nhip = 0.0
        sin = self._dong_ho()[0]
        if abs(sin) > 0.3:
            nen_cham = [sin > 0, sin <= 0]
            for i in range(2):
                if cham[i] == nen_cham[i]:
                    thuong_nhip += 0.5
                if not nen_cham[i]:
                    thuong_nhip += 0.5 * float(np.clip(v_chan[i], 0, 1.5))
        phat_bay = 1.0 * (not cham.any())

        lech_mau = float(np.sum((self.data.qpos[7:17] - mau[:10]) ** 2))
        thuong_bat_chuoc = 1.0 * np.exp(-1.0 * lech_mau)

        phat_lech = 0.5 * abs(y) + 0.5 * vy**2 + 1.0 * abs(huong_mat)

        phat_giat = 0.02 * float(np.sum((action - self.hanh_dong_truoc) ** 2))
        phat_gong = 0.02 * float(np.sum(action**2))
        self.hanh_dong_truoc = action.copy()

        reward = (thuong_song + thuong_thang + thuong_toc_do + thuong_nhip + thuong_bat_chuoc
                  - phat_bay - phat_lech - phat_giat - phat_gong)

        nga = z < 0.65 or huong_len < 0.6
        info = {"x": self.data.qpos[0], "vx": vx, "cham_dat": cham}
        return self._quan_sat(), reward, nga, False, info


def tao_moi_truong():
    return gym.wrappers.TimeLimit(RobotDiBo(), max_episode_steps=1000)


def huan_luyen(tong_so_buoc=5_000_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.callbacks import CheckpointCallback

    env = make_vec_env(tao_moi_truong, n_envs=4)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256,
                learning_rate=lambda tien_do: 3e-4 * tien_do,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0),
                verbose=1, tensorboard_log=os.path.join(THU_MUC, "nhat_ky"), device="cpu")
    luu = CheckpointCallback(save_freq=250_000, save_path=os.path.join(THU_MUC, "luu_di_bo"),
                             name_prefix="ppo_di_bo", save_vecnormalize=True)
    model.learn(total_timesteps=tong_so_buoc, tb_log_name="di_bo", callback=luu)
    model.save(os.path.join(THU_MUC, "ppo_di_bo"))
    env.save(os.path.join(THU_MUC, "chuan_hoa_di_bo.pkl"))
    print("Xong! Da luu ppo_di_bo.zip va chuan_hoa_di_bo.pkl")


def xem(chi_dang_mau=False):
    import mujoco.viewer
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    venv = DummyVecEnv([tao_moi_truong])
    venv = VecNormalize.load(os.path.join(THU_MUC, "chuan_hoa_di_bo.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(THU_MUC, "ppo_di_bo"), device="cpu",
                     custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    env = venv.envs[0].unwrapped

    obs = venv.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = env.id_than
        v.cam.distance = 3.0
        while v.is_running():
            bat_dau = time.time()
            action, _ = model.predict(obs, deterministic=True)
            if chi_dang_mau:
                action = np.zeros_like(action)
            x_truoc = env.data.qpos[0]
            obs, _, done, info = venv.step(action)
            if done[0]:
                ly_do = "het 20 s" if info[0].get("TimeLimit.truncated") else "NGA"
                print(f"--- Luot moi ({ly_do}), da di duoc {x_truoc:.1f} m ---")
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - bat_dau)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "xem":
        xem()
    elif len(sys.argv) > 1 and sys.argv[1] == "mau":
        xem(chi_dang_mau=True)
    else:
        huan_luyen()
