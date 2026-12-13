
import os, sys, pickle
import numpy as np
import gymnasium as gym

from stand import THU_MUC
from turn_in_place import RobotXoayTaiCho
import turn_in_place


class G1(RobotXoayTaiCho):
    FILE_ROBOT = os.path.join(THU_MUC, "g1_model.xml")
    TEN_THAN = "pelvis"
    BUOC_VAT_LY_MOI_LAN = 10
    CAO_NGA = 0.5
    KHOP = {"xoay": (2, 8), "hong": (0, 6), "goi": (3, 9), "co_chan": (4, 10), "vai": (12, 15)}
    TU_THE_DUNG = np.array([
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
        0.2, 0.2, 1.0,
        0.2, -0.2, 1.0,
    ])

    KP_CHAN, KV_CHAN = 300.0, 15.0
    KP_CO_CHAN, KV_CO_CHAN = 150.0, 8.0
    BIEN_DO_HONG = 0.2
    BIEN_DO_GOI = 0.4
    KP_RE, KI_RE, GIOI_HAN_BU = 0.5, 1.0, 0.5

    def __init__(self):
        super().__init__()
        for i in range(12):
            co_chan = self.model.actuator(i).name.split("_")[1] == "ankle"
            kp, kv = (self.KP_CO_CHAN, self.KV_CO_CHAN) if co_chan else (self.KP_CHAN, self.KV_CHAN)
            self.model.actuator_gainprm[i, 0] = kp
            self.model.actuator_biasprm[i, 1] = -kp
            self.model.actuator_biasprm[i, 2] = -kv
        self.than_ban_chan = [self.model.geom_bodyid[g] for g in self.id_ban_chan]

    def _reset_g1(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        import mujoco
        thap_nhat = min(self.data.geom_xpos[g][2] - self.model.geom_size[g][0]
                        for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in self.than_ban_chan)
        self.data.qpos[2] -= thap_nhat
        mujoco.mj_forward(self.model, self.data)
        return self._quan_sat(), info

    BIEN_DO_TAY = 0.5
    PHAT_LAC = 0.3
    PHAT_XOAY_THUA = 0.2
    PHAT_TRUOT = 1.0
    PHAT_GIAT_THEM = 0.3
    LOC_HANH_DONG = 0.5
    BIEN_DO_TAY_AI = 0.15

    def _bien_do_ai(self):
        bd = np.full(18, self.BIEN_DO) * self.muc_buoc
        bd[12:] = self.BIEN_DO_TAY_AI * self.muc_buoc
        return bd

    def reset(self, seed=None, options=None):
        self.a_loc = np.zeros(18)
        return self._reset_g1(seed=seed, options=options)

    def step(self, action):
        a_cu = self.hanh_dong_truoc.copy()
        action = np.clip(action, -1, 1)
        self.a_loc = self.LOC_HANH_DONG * action + (1 - self.LOC_HANH_DONG) * self.a_loc
        obs, reward, nga, cut, info = super().step(self.a_loc)
        wx, wy, wz = self.data.qvel[3:6]
        w_muc_tieu = self.lenh[1] * self.muc_buoc
        vc, cham = self._van_toc_ban_chan(), self._cham_dat()
        truot = sum(float(np.linalg.norm(vc[i])) for i in range(2) if cham[i])
        reward -= (self.PHAT_LAC * (wx**2 + wy**2) + self.PHAT_XOAY_THUA * (wz - w_muc_tieu) ** 2
                   + self.PHAT_TRUOT * truot
                   + self.PHAT_GIAT_THEM * float(np.sum((action - a_cu) ** 2)))
        self.hanh_dong_truoc = action.copy()
        return obs, reward, nga, cut, info

    def _cham_dat(self):
        cham = np.zeros(2, dtype=bool)
        for c in self.data.contact[: self.data.ncon]:
            if self.id_san not in (c.geom1, c.geom2):
                continue
            khac = c.geom2 if c.geom1 == self.id_san else c.geom1
            b = self.model.geom_bodyid[khac]
            for i in range(2):
                if b == self.than_ban_chan[i]:
                    cham[i] = True
        return cham


def tao_moi_truong(giai_doan=2):
    """giai_doan 1: chi tap DI (toc do + re), luon bat dau bang di. 2: day du nhu turn_in_place."""
    e = G1()
    if giai_doan == 1:
        e.XAC_SUAT_DUNG, e.XAC_SUAT_XOAY, e.BAT_DAU_DUNG = 0.0, 0.0, False
    return gym.wrappers.TimeLimit(e, max_episode_steps=1000)


THU_TU = np.array([2, 1, 0, 3, 4, 5, 8, 7, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17])


def transfer_from_turn_in_place(model, env):
    """Hai robot cung co 18 dong co, cung kieu khop (cung truc quay, cung chieu duong), chi khac THU TU.
    Ta doi cho tung cot/hang cua mang no-ron cho dung khop. Than G1 nang hon, cao hon, dong co
    cung hon, nen bo nao chi la diem xuat phat; G1 phai hoc tiep de quen voi than moi."""
    from stable_baselines3 import PPO
    cu = PPO.load(os.path.join(THU_MUC, "ppo_xoay_tai_cho"), device="cpu",
                  custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    vt = np.arange(55)
    vt[5 + THU_TU] = 5 + np.arange(18)
    vt[29 + THU_TU] = 29 + np.arange(18)
    nao_cu, nao_moi = cu.policy.state_dict(), model.policy.state_dict()
    for ten in nao_moi:
        w = nao_cu[ten].clone()
        if ten in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            w = w[:, vt]
        elif ten.startswith("action_net") or ten == "log_std":
            moi = w.clone()
            moi[THU_TU] = w
            w = moi
        nao_moi[ten] = w
    model.policy.load_state_dict(nao_moi)
    with open(os.path.join(THU_MUC, "chuan_hoa_xoay_tai_cho.pkl"), "rb") as f:
        cu_chuan_hoa = pickle.load(f)
    env.obs_rms.mean[:] = cu_chuan_hoa.obs_rms.mean[vt]
    env.obs_rms.var[:] = cu_chuan_hoa.obs_rms.var[vt]
    env.obs_rms.count = 1e5
    print("Da chep bo nao turn_in_place sang G1, hoc tiep tu do.")


def huan_luyen(giai_doan, tong_so_buoc):
    """Hoc theo 2 GIAI DOAN (nhu cach ta da day robot cu qua walk -> turn_in_place):
    1. Chep bo nao turn_in_place, roi chi tap di (5 trieu buoc) cho quen than G1.
    2. Hoc tiep tu giai doan 1 voi du moi viec: dung yen, di, re, dung lai, xoay tai cho."""
    _kiem_tra_file_g1()
    from functools import partial
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize, SubprocVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback

    env = make_vec_env(partial(tao_moi_truong, giai_doan), n_envs=4, vec_env_cls=SubprocVecEnv)
    if giai_doan == 1:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256,
                    learning_rate=lambda tien_do: 1e-4 * tien_do,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
                    policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0),
                    verbose=1, tensorboard_log=os.path.join(THU_MUC, "nhat_ky"), device="cpu")
        transfer_from_turn_in_place(model, env)
        ten = "g1_giai_doan_1"
    else:
        env = VecNormalize.load(os.path.join(THU_MUC, "chuan_hoa_g1_giai_doan_1.pkl"), env)
        env.training, env.norm_reward = True, True
        lr = lambda tien_do: 7e-5 * tien_do
        model = PPO.load(os.path.join(THU_MUC, "ppo_g1_giai_doan_1"), env=env, device="cpu",
                         custom_objects={"learning_rate": lr, "lr_schedule": lr})
        ten = "g1"
    luu = CheckpointCallback(save_freq=250_000, save_path=os.path.join(THU_MUC, "luu_" + ten),
                             name_prefix="ppo_" + ten, save_vecnormalize=True)
    model.learn(total_timesteps=tong_so_buoc, tb_log_name=ten, callback=luu)
    model.save(os.path.join(THU_MUC, "ppo_" + ten))
    env.save(os.path.join(THU_MUC, "chuan_hoa_" + ten + ".pkl"))
    print(f"Xong giai doan {giai_doan}! Da luu ppo_{ten}.zip va chuan_hoa_{ten}.pkl")


def _kiem_tra_file_g1():
    if not os.path.exists(G1.FILE_ROBOT):
        sys.exit("Chua co g1_model.xml. Chay truoc (mot lan, can mang):  python download_g1.py")


def xem():
    _kiem_tra_file_g1()
    turn_in_place.xem("ppo_g1", "chuan_hoa_g1.pkl", Lop=G1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "xem":
        xem()
    elif len(sys.argv) > 1 and sys.argv[1] in ("1", "2"):
        huan_luyen(int(sys.argv[1]), 5_000_000 if sys.argv[1] == "1" else 8_000_000)
    else:
        huan_luyen(1, 5_000_000)
        huan_luyen(2, 8_000_000)
