
import os, sys, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

THU_MUC = os.path.dirname(os.path.abspath(__file__))
FILE_ROBOT = os.path.join(THU_MUC, "humanoid_v2.xml")


class RobotDungThangBang(gym.Env):
    """Robot phai dung vung, bi day bat ngo thi phai giu khong nga."""

    BUOC_VAT_LY_MOI_LAN = 4
    BIEN_DO = 0.3
    LUC_DAY = (20.0, 100.0)
    THOI_GIAN_DAY = 0.1
    KHOANG_CACH_DAY = (2.0, 4.0)

    TU_THE_DUNG = np.array([
        0.0, -0.2, 0.4, -0.2, 0.0,
        0.0, -0.2, 0.4, -0.2, 0.0,
        0.0, 0.15, -0.3,
        0.0, -0.15, -0.3,
    ])

    metadata = {"render_modes": []}
    FILE_ROBOT = FILE_ROBOT
    TEN_THAN, TEN_SAN = "than", "san"
    TEN_BAN_CHAN = ("ban_chan_trai", "ban_chan_phai")
    CAO_NGA = 0.65

    def __init__(self, co_day=True):
        self.model = mujoco.MjModel.from_xml_path(self.FILE_ROBOT)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * self.BUOC_VAT_LY_MOI_LAN
        self.co_day = co_day
        self.id_than = self.model.body(self.TEN_THAN).id
        self.id_san = self.model.geom(self.TEN_SAN).id
        self.id_ban_chan = [self.model.geom(t).id for t in self.TEN_BAN_CHAN]
        self.ctrl_min = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_max = self.model.actuator_ctrlrange[:, 1]

        nu = self.model.nu
        self.action_space = spaces.Box(-1.0, 1.0, shape=(nu,), dtype=np.float32)
        so_quan_sat = len(self._quan_sat())
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(so_quan_sat,), dtype=np.float64)

    def _quan_sat(self):
        q, v = self.data.qpos, self.data.qvel
        cham = self._cham_dat().astype(float)
        return np.concatenate([q[2:], v, cham])

    def _cham_dat(self):
        cham = np.zeros(2, dtype=bool)
        for c in self.data.contact[: self.data.ncon]:
            for i, g in enumerate(self.id_ban_chan):
                if {c.geom1, c.geom2} == {g, self.id_san}:
                    cham[i] = True
        return cham

    def _huong_len(self):
        return self.data.xmat[self.id_than][8]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[7:] = self.TU_THE_DUNG + self.np_random.uniform(-0.05, 0.05, self.model.nu)
        self.data.ctrl[:] = self.TU_THE_DUNG
        mujoco.mj_forward(self.model, self.data)
        self.t = 0.0
        self.t_day_tiep = self.np_random.uniform(*self.KHOANG_CACH_DAY)
        self.luc_day = np.zeros(3)
        self.xy_goc = self.data.qpos[:2].copy()
        self.t_het_day = -1.0
        return self._quan_sat(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        muc_tieu = self.TU_THE_DUNG + self.BIEN_DO * action
        self.data.ctrl[:] = np.clip(muc_tieu, self.ctrl_min, self.ctrl_max)

        if self.co_day and self.t >= self.t_day_tiep:
            goc = self.np_random.uniform(0, 2 * np.pi)
            do_lon = self.np_random.uniform(*self.LUC_DAY)
            self.luc_day = do_lon * np.array([np.cos(goc), np.sin(goc), 0.0])
            self.t_het_day = self.t + self.THOI_GIAN_DAY
            self.t_day_tiep = self.t + self.np_random.uniform(*self.KHOANG_CACH_DAY)
        self.data.xfrc_applied[self.id_than, :3] = self.luc_day if self.t < self.t_het_day else 0.0

        for _ in range(self.BUOC_VAT_LY_MOI_LAN):
            mujoco.mj_step(self.model, self.data)
        self.t += self.dt

        z = self.data.qpos[2]
        huong_len = self._huong_len()
        vx, vy = self.data.qvel[0], self.data.qvel[1]
        cham = self._cham_dat()

        thuong_song = 1.0
        thuong_thang = 1.0 * huong_len
        phat_thap = 2.0 * max(0.0, 0.85 - z)
        phat_troi = 0.2 * (vx**2 + vy**2)
        phat_xa = 1.0 * float(np.linalg.norm(self.data.qpos[:2] - self.xy_goc))
        phat_gong = 0.02 * float(np.sum(action**2))
        phat_rung = 0.0005 * float(np.sum(self.data.qvel[6:] ** 2))
        phat_mot_chan = 0.5 * (not cham.all())
        reward = thuong_song + thuong_thang - phat_thap - phat_troi - phat_xa - phat_gong - phat_rung - phat_mot_chan

        nga = z < self.CAO_NGA or huong_len < 0.6
        info = {"bi_day": self.t < self.t_het_day, "z": z, "huong_len": huong_len}
        return self._quan_sat(), reward, nga, False, info


def tao_moi_truong(co_day=True):
    return gym.wrappers.TimeLimit(RobotDungThangBang(co_day=co_day), max_episode_steps=1000)


def huan_luyen(tong_so_buoc=3_000_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    env = make_vec_env(tao_moi_truong, n_envs=4)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256,
                learning_rate=lambda tien_do: 3e-4 * tien_do,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
                policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.0),
                verbose=1, tensorboard_log=os.path.join(THU_MUC, "nhat_ky"), device="cpu")
    model.learn(total_timesteps=tong_so_buoc, tb_log_name="dung_thang_bang")
    model.save(os.path.join(THU_MUC, "ppo_dung"))
    env.save(os.path.join(THU_MUC, "chuan_hoa_dung.pkl"))
    print("Xong! Da luu ppo_dung.zip va chuan_hoa_dung.pkl")


def xem():
    import mujoco.viewer
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    venv = DummyVecEnv([tao_moi_truong])
    venv = VecNormalize.load(os.path.join(THU_MUC, "chuan_hoa_dung.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(THU_MUC, "ppo_dung"), device="cpu")
    env = venv.envs[0].unwrapped

    print("Meo: nhay dup vao than robot, giu Ctrl + keo chuot PHAI de tu tay day robot.")
    obs = venv.reset()
    dang_day = False
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        while v.is_running():
            bat_dau = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(action)
            if info[0]["bi_day"] and not dang_day:
                print(f"t={env.t:5.2f}s  BI DAY! luc = {np.linalg.norm(env.luc_day):.0f} N")
            dang_day = info[0]["bi_day"]
            if done[0]:
                ly_do = "het 20 s, van dung" if info[0].get("TimeLimit.truncated") else "NGA"
                print(f"--- Luot moi ({ly_do}) ---")
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - bat_dau)))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "xem":
        xem()
    else:
        huan_luyen()
