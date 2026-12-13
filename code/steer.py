
import os, sys, time, pickle
import numpy as np
import gymnasium as gym
import mujoco

from stand import THU_MUC
from walk import RobotDiBo

VI_TRI_KHOP_CU = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
KHOP_XOAY = [0, 6]


class RobotNgheLenh(RobotDiBo):
    FILE_ROBOT = os.path.join(THU_MUC, "humanoid_v3.xml")
    TU_THE_DUNG = np.array([
        0.0, 0.0, -0.2, 0.4, -0.2, 0.0,
        0.0, 0.0, -0.2, 0.4, -0.2, 0.0,
        0.0, 0.15, -0.3,
        0.0, -0.15, -0.3,
    ])
    KHOP = {"xoay": (0, 6), "hong": (2, 8), "goi": (3, 9), "co_chan": (4, 10), "vai": (12, 15)}
    TOC_DO = (0.3, 0.7)
    RE = (-0.4, 0.4)
    DOI_LENH = (1.5, 6.0)
    TOC_DO_DOI_LENH = np.array([0.3, 0.4])
    HE_SO_XOAY = 1.5

    def __init__(self):
        self.lenh = np.array([0.5, 0.0])
        self.lenh_dich = self.lenh.copy()
        self.w_loc, self.tich_phan_sai, self.lenh_re_cu = 0.0, 0.0, 0.0
        super().__init__()

    def _lenh_ngau_nhien(self):
        v = self.np_random.uniform(*self.TOC_DO)
        w = 0.0 if self.np_random.random() < 0.25 else self.np_random.uniform(*self.RE)
        return np.array([v, w])

    def _quan_sat(self):
        qs = np.concatenate([super()._quan_sat(), self.lenh])
        g = self._huong_mat()
        bo_yaw = np.array([np.cos(-g / 2), 0.0, 0.0, np.sin(-g / 2)])
        q_moi = np.zeros(4)
        mujoco.mju_mulQuat(q_moi, bo_yaw, self.data.qpos[3:7])
        if q_moi[0] < 0:
            q_moi = -q_moi
        qs[1:5] = q_moi
        qs[23:25] = self._ve_khung_than(self.data.qvel[0:2])
        return qs

    def _dang_mau(self):
        v, w = self.lenh
        a = self.BIEN_DO_HONG * v / 0.5
        sin, cos = self._dong_ho()
        q = self.TU_THE_DUNG.copy()
        hong_t = -0.2 - a * cos
        hong_p = -0.2 + a * cos
        goi_t = 0.4 + self.BIEN_DO_GOI * max(0.0, -sin)
        goi_p = 0.4 + self.BIEN_DO_GOI * max(0.0, sin)
        K = self.KHOP
        q[K["hong"][0]], q[K["goi"][0]], q[K["co_chan"][0]] = hong_t, goi_t, -(hong_t + goi_t)
        q[K["hong"][1]], q[K["goi"][1]], q[K["co_chan"][1]] = hong_p, goi_p, -(hong_p + goi_p)
        g = self._re_da_bu() * self.CHU_KY / 4 * self.HE_SO_XOAY
        q[K["xoay"][0]] = g * cos
        q[K["xoay"][1]] = -g * cos
        q[K["vai"][0]] = self.BIEN_DO_TAY * cos * v / 0.5
        q[K["vai"][1]] = -self.BIEN_DO_TAY * cos * v / 0.5
        return q

    KP_RE = 1.5
    KI_RE = 2.0
    GIOI_HAN_BU = 0.8
    GIOI_HAN_TICH_PHAN = 0.5
    BU_RE = False

    def _re_da_bu(self):
        w_lenh = self.lenh[1]
        if not self.BU_RE:
            return w_lenh
        sai = w_lenh - self.w_loc
        return float(np.clip(w_lenh + self.KP_RE * sai + self.KI_RE * self.tich_phan_sai, -self.GIOI_HAN_BU, self.GIOI_HAN_BU))

    def _cap_nhat_bo_bu(self, w_that):
        a = self.dt / self.CHU_KY
        self.w_loc = (1 - a) * self.w_loc + a * w_that
        if self.lenh[1] * self.lenh_re_cu < 0 or (self.lenh[1] == 0) != (self.lenh_re_cu == 0):
            self.tich_phan_sai = 0.0
        self.lenh_re_cu = self.lenh[1]
        g = self.GIOI_HAN_TICH_PHAN
        self.tich_phan_sai = float(np.clip(self.tich_phan_sai + (self.lenh[1] - self.w_loc) * self.dt, -g, g))

    def _ve_khung_than(self, vec_xy):
        g = self._huong_mat()
        c, s = np.cos(g), np.sin(g)
        return np.array([c * vec_xy[0] + s * vec_xy[1], -s * vec_xy[0] + c * vec_xy[1]])

    def _x_ban_chan(self):
        return np.array([self._ve_khung_than(self.data.geom_xpos[g][:2])[0] for g in self.id_ban_chan])

    def _lenh_de_cham(self):
        return self.lenh

    def _bien_do_ai(self):
        return self.BIEN_DO

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.lenh = self._lenh_ngau_nhien()
        self.lenh_dich = self.lenh.copy()
        self.t_doi_lenh = self.np_random.uniform(*self.DOI_LENH)
        self.w_loc = 0.0
        self.tich_phan_sai = 0.0
        self.lenh_re_cu = 0.0
        self.x_chan_cu = self._x_ban_chan()
        return self._quan_sat(), {}

    def step(self, action):
        if self.t >= self.t_doi_lenh:
            self.lenh_dich = self._lenh_ngau_nhien()
            self.t_doi_lenh = self.t + self.np_random.uniform(*self.DOI_LENH)
        buoc = self.TOC_DO_DOI_LENH * self.dt
        self.lenh = self.lenh + np.clip(self.lenh_dich - self.lenh, -buoc, buoc)

        action = np.clip(action, -1, 1)
        mau = self._dang_mau()
        self.data.ctrl[:] = np.clip(mau + self._bien_do_ai() * action, self.ctrl_min, self.ctrl_max)
        for _ in range(self.BUOC_VAT_LY_MOI_LAN):
            mujoco.mj_step(self.model, self.data)
        self.t += self.dt

        z = self.data.qpos[2]
        huong_len = self._huong_len()
        v_truoc, v_ngang = self._ve_khung_than(self.data.qvel[0:2])
        w_that = self.data.qvel[5]
        self._cap_nhat_bo_bu(w_that)
        cham = self._cham_dat()
        x_chan = self._x_ban_chan()
        v_chan = (x_chan - self.x_chan_cu) / self.dt
        self.x_chan_cu = x_chan
        v_lenh, w_lenh = self._lenh_de_cham()

        thuong_song = 0.5
        m = self.data.xmat[self.id_than]
        nghieng_ngang = np.arcsin(np.clip(m[7], -1, 1))
        nghieng_doc = np.arcsin(np.clip(-m[6], -1, 1))
        thuong_thang = 1.0 * np.exp(-(nghieng_ngang**2 + nghieng_doc**2) / 0.01)
        sai_v = (v_truoc - v_lenh) ** 2
        sai_w = (w_that - w_lenh) ** 2
        thuong_toc_do = 1.0 * np.exp(-sai_v / 0.1) + 1.0 * np.exp(-sai_v / 0.01)
        thuong_re = 1.0 * np.exp(-sai_w / 0.1) + 1.5 * np.exp(-sai_w / 0.01)
        phat_ngang = 0.5 * v_ngang**2

        thuong_nhip = 0.0
        thuong_vung = 0.0
        sin = self._dong_ho()[0]
        if abs(sin) > 0.3:
            nen_cham = [sin > 0, sin <= 0]
            for i in range(2):
                if cham[i] == nen_cham[i]:
                    thuong_nhip += 0.5
                if not nen_cham[i]:
                    thuong_vung += 0.5 * float(np.clip(v_chan[i], 0, 1.5))
        thuong_nhip += thuong_vung
        self._thuong_nhip_cuoi = thuong_nhip
        self._thuong_vung_cuoi = thuong_vung
        phat_bay = 1.0 * (not cham.any())

        lech_mau = float(np.sum((self.data.qpos[7:19] - mau[:12]) ** 2))
        thuong_bat_chuoc = 1.0 * np.exp(-1.0 * lech_mau)

        phat_giat = 0.02 * float(np.sum((action - self.hanh_dong_truoc) ** 2))
        phat_gong = 0.02 * float(np.sum(action**2))
        self.hanh_dong_truoc = action.copy()

        reward = (thuong_song + thuong_thang + thuong_toc_do + thuong_re + thuong_nhip + thuong_bat_chuoc
                  - phat_ngang - phat_bay - phat_giat - phat_gong)

        nga = z < self.CAO_NGA or huong_len < 0.6
        info = {"v_truoc": v_truoc, "w": w_that, "lenh": self.lenh.copy()}
        return self._quan_sat(), reward, nga, False, info


def tao_moi_truong():
    return gym.wrappers.TimeLimit(RobotNgheLenh(), max_episode_steps=1000)


def _vi_tri_quan_sat_cu():
    """Quan sat cu (47 so, robot v2) nam o dau trong quan sat moi (53 so, robot v3)."""
    vt = list(range(5))
    vt += list(5 + VI_TRI_KHOP_CU)
    vt += list(range(23, 29))
    vt += list(29 + VI_TRI_KHOP_CU)
    vt += [47, 48, 49, 50]
    return np.array(vt)


def transfer_from_walk(model, env):
    """Transfer learning: chep bo nao robot walk (da biet di) vao bo nao moi.
    - Moi so quan sat cu duoc noi vao DUNG cho cua no trong quan sat moi.
    - Moi dong co cu giu nguyen lenh cua no.
    - Phan moi (2 khop xoay hong, 2 so lenh) bat dau bang 0: luc dau robot di y nhu walk,
      roi tu tu hoc cach dung khop moi va nghe lenh."""
    from stable_baselines3 import PPO
    cu = PPO.load(os.path.join(THU_MUC, "ppo_di_bo"), device="cpu",
                  custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    nao_cu, nao_moi = cu.policy.state_dict(), model.policy.state_dict()
    vt_qs = _vi_tri_quan_sat_cu()
    for ten in nao_moi:
        w_cu, w_moi = nao_cu[ten], nao_moi[ten].clone()
        if w_cu.shape == w_moi.shape:
            w_moi = w_cu.clone()
        elif ten.endswith("0.weight"):
            w_moi.zero_()
            w_moi[:, vt_qs] = w_cu
        elif ten.startswith("action_net"):
            w_moi.zero_()
            w_moi[VI_TRI_KHOP_CU] = w_cu
        elif ten == "log_std":
            w_moi[:] = -1.0
            w_moi[VI_TRI_KHOP_CU] = w_cu
        nao_moi[ten] = w_moi
    model.policy.load_state_dict(nao_moi)

    with open(os.path.join(THU_MUC, "chuan_hoa_di_bo.pkl"), "rb") as f:
        cu_chuan_hoa = pickle.load(f)
    env.obs_rms.mean[:] = 0.0
    env.obs_rms.var[:] = 0.01
    env.obs_rms.mean[vt_qs] = cu_chuan_hoa.obs_rms.mean
    env.obs_rms.var[vt_qs] = cu_chuan_hoa.obs_rms.var
    env.obs_rms.mean[51:] = [0.5, 0.0]
    env.obs_rms.var[51:] = [0.015, 0.05]
    env.obs_rms.count = 1e5
    print("Da chep bo nao tu walk, hoc tiep tu do.")


def huan_luyen(tong_so_buoc=8_000_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from stable_baselines3.common.callbacks import CheckpointCallback

    env = make_vec_env(tao_moi_truong, n_envs=4)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256,
                learning_rate=lambda tien_do: 1e-4 * tien_do,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0),
                verbose=1, tensorboard_log=os.path.join(THU_MUC, "nhat_ky"), device="cpu")
    transfer_from_walk(model, env)
    luu = CheckpointCallback(save_freq=250_000, save_path=os.path.join(THU_MUC, "luu_lai_robot"),
                             name_prefix="ppo_lai", save_vecnormalize=True)
    model.learn(total_timesteps=tong_so_buoc, tb_log_name="lai_robot", callback=luu)
    model.save(os.path.join(THU_MUC, "ppo_lai"))
    env.save(os.path.join(THU_MUC, "chuan_hoa_lai.pkl"))
    print("Xong! Da luu ppo_lai.zip va chuan_hoa_lai.pkl")


def _doc_phim_terminal(xu_ly, dang_chay):
    """Doc phim go trong cua so TERMINAL (du phong neu cua so MuJoCo khong nhan phim mui ten).
    Chay trong mot luong rieng. Chi dung tren Linux/macOS."""
    try:
        import termios, tty, select
    except ImportError:
        return
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    cu = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while dang_chay[0]:
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                continue
            c = sys.stdin.read(1)
            if c == "\x1b":
                c2 = sys.stdin.read(2)
                c = {"[A": "w", "[B": "s", "[D": "a", "[C": "d"}.get(c2, "")
            xu_ly(c.lower())
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, cu)


def xem(bu_re=True):
    import threading
    import mujoco.viewer
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    venv = DummyVecEnv([RobotNgheLenh])
    venv = VecNormalize.load(os.path.join(THU_MUC, "chuan_hoa_lai.pkl"), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(THU_MUC, "ppo_lai"), device="cpu",
                     custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    env = venv.envs[0].unwrapped
    env.BU_RE = bu_re
    lenh = np.array([0.5, 0.0])

    def doi_lenh(phim):
        if phim == "a":   lenh[1] = 0.4 if lenh[1] >= 0.3 else 0.3
        elif phim == "d": lenh[1] = -0.4 if lenh[1] <= -0.3 else -0.3
        elif phim == "w": lenh[0] = min(lenh[0] + 0.1, 0.7)
        elif phim == "s": lenh[0] = max(lenh[0] - 0.1, 0.3)
        elif phim == "x": lenh[1] = 0.0
        else: return
        print(f"LENH: toc do {lenh[0]:.1f} m/s, re {lenh[1]:+.1f} rad/s")

    def bam_phim_mujoco(ma_phim):
        doi_lenh({263: "a", 262: "d", 265: "w", 264: "s", 88: "x"}.get(ma_phim, ""))

    print("LAI ROBOT (bam, khong can giu):")
    print("  mui ten TRAI / PHAI : re trai / re phai (bam 2 lan: re gat hon)")
    print("  mui ten LEN / XUONG : nhanh / cham")
    print("  X                   : di thang")
    print("  Bam trong cua so MuJoCo. Neu khong an, bam vao cua so TERMINAL nay roi dung")
    print("  mui ten hoac W/A/S/D/X.")
    dang_chay = [True]
    threading.Thread(target=_doc_phim_terminal, args=(doi_lenh, dang_chay), daemon=True).start()

    venv.reset()
    huong_cu, da_quay = env._huong_mat(), 0.0
    try:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=bam_phim_mujoco) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = env.id_than
            v.cam.distance = 3.5
            v.cam.elevation = -30
            w_tb = 0.0
            while v.is_running():
                bat_dau = time.time()
                env.lenh_dich = lenh.copy()
                env.t_doi_lenh = np.inf
                obs = venv.normalize_obs(env._quan_sat()[None])
                action, _ = model.predict(obs, deterministic=True)
                _, _, done, info = venv.step(action)
                w_tb = 0.98 * w_tb + 0.02 * info[0]["w"]
                if done[0]:
                    print("--- Robot nga, bat dau lai ---")
                    da_quay, huong_cu = 0.0, env._huong_mat()
                huong = env._huong_mat()
                da_quay += np.degrees((huong - huong_cu + np.pi) % (2 * np.pi) - np.pi)
                huong_cu = huong
                if hasattr(v, "set_texts"):
                    v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 "Lenh toc do\nLenh re\nRe that\nDa quay",
                                 f"{lenh[0]:.1f} m/s\n{lenh[1]:+.1f} rad/s\n{w_tb:+.2f} rad/s\n{da_quay:+.0f} do"))
                v.sync()
                time.sleep(max(0.0, env.dt - (time.time() - bat_dau)))
    finally:
        dang_chay[0] = False


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "xem":
        xem()
    elif len(sys.argv) > 1 and sys.argv[1] == "khongbu":
        xem(bu_re=False)
    else:
        huan_luyen()
