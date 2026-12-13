
import os, sys, time, pickle, threading
import numpy as np
import gymnasium as gym

from stand import THU_MUC
from steer import _doc_phim_terminal
from stop_turn import RobotDungDiQuay, _goc_lech


class RobotXoayTaiCho(RobotDungDiQuay):
    TOC_DO_MUC_TIEN = 1.0 / 1.2
    XAC_SUAT_XOAY = 0.4

    def __init__(self):
        self.muc_tien = 1.0
        self.muon_xoay = False
        super().__init__()

    def _chon_lenh_moi(self):
        super()._chon_lenh_moi()
        self.muon_xoay = False
        if not self.muon_dung and self.np_random.random() < self.XAC_SUAT_XOAY:
            self.muon_xoay = True
            w = 0.0 if self.np_random.random() < 0.2 else self.np_random.uniform(-0.4, 0.4)
            self.lenh_dich = np.array([self.TOC_DO[0], w])

    def _muc_tien_dich(self):
        return 0.0 if self.muon_xoay else 1.0

    def _quan_sat(self):
        return np.concatenate([super()._quan_sat(), [self.muc_tien]])

    def _dang_mau(self):
        v_that = self.lenh[0]
        self.lenh[0] = v_that * self.muc_tien
        try:
            return super()._dang_mau()
        finally:
            self.lenh[0] = v_that

    def _lenh_de_cham(self):
        b, f = self.muc_buoc, self.muc_tien
        return np.array([self.lenh[0] * b * f, self.lenh[1] * b])

    def reset(self, seed=None, options=None):
        self.muon_xoay = False
        obs, info = super().reset(seed=seed)
        self.muc_tien = 1.0
        return self._quan_sat(), info

    def step(self, action):
        if self.muon_dung:
            self.muon_xoay = False
        buoc = self.TOC_DO_MUC_TIEN * self.dt
        self.muc_tien += float(np.clip(self._muc_tien_dich() - self.muc_tien, -buoc, buoc))
        obs, reward, nga, cut, info = super().step(action)
        reward -= (1 - self.muc_tien) * self.muc_buoc * self._thuong_vung_cuoi
        info["muc_tien"] = self.muc_tien
        return obs, reward, nga, cut, info


def tao_moi_truong():
    return gym.wrappers.TimeLimit(RobotXoayTaiCho(), max_episode_steps=1000)


def transfer_from_stop_turn(model, env):
    """Chep bo nao stop_turn (54 so) sang bo nao moi (55 so); so moi (muc tien) bat dau trong so 0."""
    from stable_baselines3 import PPO
    cu = PPO.load(os.path.join(THU_MUC, "ppo_dung_di_quay"), device="cpu",
                  custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    nao_cu, nao_moi = cu.policy.state_dict(), model.policy.state_dict()
    for ten in nao_moi:
        w_cu, w_moi = nao_cu[ten], nao_moi[ten].clone()
        if w_cu.shape == w_moi.shape:
            w_moi = w_cu.clone()
        else:
            w_moi.zero_()
            w_moi[:, :54] = w_cu
        nao_moi[ten] = w_moi
    model.policy.load_state_dict(nao_moi)
    with open(os.path.join(THU_MUC, "chuan_hoa_dung_di_quay.pkl"), "rb") as f:
        cu_chuan_hoa = pickle.load(f)
    env.obs_rms.mean[:54] = cu_chuan_hoa.obs_rms.mean
    env.obs_rms.var[:54] = cu_chuan_hoa.obs_rms.var
    env.obs_rms.mean[54], env.obs_rms.var[54] = 0.8, 0.15
    env.obs_rms.count = 1e5
    print("Da chep bo nao tu stop_turn, hoc tiep tu do.")


def huan_luyen(tong_so_buoc=12_000_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize, SubprocVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback

    env = make_vec_env(tao_moi_truong, n_envs=4, vec_env_cls=SubprocVecEnv)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256,
                learning_rate=lambda tien_do: 1e-4 * tien_do,
                gamma=0.99, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0),
                verbose=1, tensorboard_log=os.path.join(THU_MUC, "nhat_ky"), device="cpu")
    transfer_from_stop_turn(model, env)
    luu = CheckpointCallback(save_freq=250_000, save_path=os.path.join(THU_MUC, "luu_xoay_tai_cho"),
                             name_prefix="ppo_xoay", save_vecnormalize=True)
    model.learn(total_timesteps=tong_so_buoc, tb_log_name="xoay_tai_cho", callback=luu)
    model.save(os.path.join(THU_MUC, "ppo_xoay_tai_cho"))
    env.save(os.path.join(THU_MUC, "chuan_hoa_xoay_tai_cho.pkl"))
    print("Xong! Da luu ppo_xoay_tai_cho.zip va chuan_hoa_xoay_tai_cho.pkl")


def xem(ten_mo_hinh="ppo_xoay_tai_cho", ten_chuan_hoa="chuan_hoa_xoay_tai_cho.pkl", Lop=None):
    import mujoco, mujoco.viewer
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    Lop = Lop or RobotXoayTaiCho
    Lop.BAT_DAU_DUNG = True
    venv = DummyVecEnv([Lop])
    venv = VecNormalize.load(os.path.join(THU_MUC, ten_chuan_hoa), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(THU_MUC, ten_mo_hinh), device="cpu",
                     custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    env = venv.envs[0].unwrapped
    env.BU_RE = getattr(Lop, "BU_RE_KHI_LAI", True)

    lenh = np.array([0.3, 0.0])
    tt = {"dung": True, "xoay": False, "che_do": "DUNG YEN", "quay_dau": None, "dung_sau_quay": False,
          "huong_giu": None, "toc_do_cu": 0.5}
    huong = {"loc": 0.0}

    def doi_lenh(phim):
        if phim == "space":
            lenh[:] = [0.3, 0.0]
            tt.update(dung=True, xoay=False, che_do="DUNG YEN", quay_dau=None, huong_giu=None)
        elif phim == "len":
            if not tt["dung"] and tt["che_do"] == "DI THANG":
                lenh[0] = min(lenh[0] + 0.1, 0.7)
            else:
                lenh[0] = 0.5
            lenh[1] = 0.0
            tt.update(dung=False, xoay=False, che_do="DI THANG", quay_dau=None, huong_giu=huong["loc"])
        elif phim == "xuong":
            dang_di = not tt["dung"] and not tt["xoay"]
            if dang_di:
                tt["toc_do_cu"] = lenh[0]
            tt.update(dung_sau_quay=not dang_di, dung=False, xoay=True, che_do="QUAY DAU",
                      quay_dau=huong["loc"] + np.pi, huong_giu=None)
            lenh[0] = 0.3
        elif phim in ("trai", "phai"):
            dau = 1.0 if phim == "trai" else -1.0
            tai_cho = tt["dung"] or tt["xoay"]
            if tai_cho:
                lenh[0] = 0.3
            lenh[1] = dau * (0.4 if lenh[1] * dau >= 0.3 else 0.3)
            ten = ("XOAY " if tai_cho else "RE ") + ("TRAI" if dau > 0 else "PHAI")
            tt.update(dung=False, xoay=tai_cho, che_do=ten, quay_dau=None, huong_giu=None)
        else:
            return
        print(f"{tt['che_do']}: toc do {0 if tt['dung'] or tt['xoay'] else lenh[0]:.1f} m/s, re {lenh[1]:+.1f} rad/s")

    ma_glfw = {32: "space", 265: "len", 264: "xuong", 263: "trai", 262: "phai"}
    ky_tu = {" ": "space", "w": "len", "s": "xuong", "a": "trai", "d": "phai"}

    print("LAI ROBOT (bam, khong can giu). Luc dau robot DUNG YEN.")
    print("  Space        : dung lai")
    print("  mui ten LEN  : di thang (bam them: nhanh hon)")
    print("  mui ten XUONG: xoay 180 do TAI CHO. Dang di thi xoay xong di tiep theo huong moi")
    print("  TRAI / PHAI  : dang di thi re; dang dung thi xoay tai cho (bam 2 lan: nhanh hon)")
    print("  Bam trong cua so MuJoCo, hoac trong cua so TERMINAL nay (mui ten / W A S D / Space).")
    dang_chay = [True]
    threading.Thread(target=_doc_phim_terminal, args=(lambda c: doi_lenh(ky_tu.get(c, "")), dang_chay),
                     daemon=True).start()

    venv.reset()
    huong_cu, da_quay = env._huong_mat(), 0.0
    try:
        with mujoco.viewer.launch_passive(env.model, env.data,
                                          key_callback=lambda k: doi_lenh(ma_glfw.get(k, ""))) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = env.id_than
            v.cam.distance = 3.5
            v.cam.elevation = -30
            while v.is_running():
                bat_dau = time.time()
                if tt["quay_dau"] is not None:
                    con = tt["quay_dau"] - huong["loc"]
                    if con < 0.03:
                        lenh[1] = 0.0
                        if tt["dung_sau_quay"]:
                            tt.update(quay_dau=None, dung=True, xoay=False, che_do="DUNG YEN")
                        else:
                            lenh[0] = tt["toc_do_cu"]
                            tt.update(quay_dau=None, xoay=False, che_do="DI THANG", huong_giu=tt["quay_dau"])
                    else:
                        lenh[1] = float(np.clip(1.5 * con, 0.1, 0.4))
                elif tt["huong_giu"] is not None and not tt["dung"]:
                    lenh[1] = float(np.clip(getattr(Lop, "HE_SO_GIU_HUONG", 1.0) * (tt["huong_giu"] - huong["loc"]), -0.2, 0.2))
                env.muon_dung = tt["dung"]
                env.muon_xoay = tt["xoay"]
                env.lenh_dich = lenh.copy()
                obs = venv.normalize_obs(env._quan_sat()[None])
                action, _ = model.predict(obs, deterministic=True)
                _, _, done, info = venv.step(action)
                if done[0]:
                    print("--- Robot nga, bat dau lai (dung yen) ---")
                    lenh[:] = [0.3, 0.0]
                    tt.update(dung=True, xoay=False, che_do="DUNG YEN", quay_dau=None, huong_giu=None)
                    huong_cu, da_quay, huong["loc"] = env._huong_mat(), 0.0, 0.0
                huong_moi = env._huong_mat()
                da_quay += np.degrees(_goc_lech(huong_moi, huong_cu))
                huong_cu = huong_moi
                a = env.dt / env.CHU_KY
                huong["loc"] = (1 - a) * huong["loc"] + a * np.radians(da_quay)
                if hasattr(v, "set_texts"):
                    them = (f" (con {np.degrees(tt['quay_dau'] - huong['loc']):.0f} do)"
                            if tt["quay_dau"] is not None else "")
                    b, f = env.muc_buoc, env.muc_tien
                    v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 "Che do\nMuc buoc / tien\nToc do\nRe\nDa quay",
                                 f"{tt['che_do']}{them}\n{b:.2f} / {f:.2f}\n{env.lenh[0] * b * f:.2f} m/s\n"
                                 f"{env.lenh[1] * b:+.2f} rad/s\n{da_quay:+.0f} do"))
                v.sync()
                time.sleep(max(0.0, env.dt - (time.time() - bat_dau)))
    finally:
        dang_chay[0] = False


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "xem":
        xem()
    else:
        huan_luyen()
