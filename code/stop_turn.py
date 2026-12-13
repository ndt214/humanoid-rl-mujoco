
import os, sys, time, pickle, threading
import numpy as np
import gymnasium as gym

from stand import THU_MUC
from steer import RobotNgheLenh, _doc_phim_terminal


class RobotDungDiQuay(RobotNgheLenh):
    TOC_DO_MUC_BUOC = 1.0 / 1.2
    XAC_SUAT_DUNG = 0.25
    BAT_DAU_DUNG = None

    def __init__(self):
        self.muc_buoc = 1.0
        self.muon_dung = False
        super().__init__()

    def _chon_lenh_moi(self):
        self.lenh_dich = self._lenh_ngau_nhien()
        self.muon_dung = bool(self.np_random.random() < self.XAC_SUAT_DUNG)

    def _muc_buoc_dich(self):
        if not self.muon_dung:
            return 1.0
        da_cham = abs(self.lenh[0] - self.TOC_DO[0]) < 0.02 and abs(self.lenh[1]) < 0.02
        return 0.0 if da_cham else 1.0

    def _quan_sat(self):
        return np.concatenate([super()._quan_sat(), [self.muc_buoc]])

    def _dang_mau(self):
        q = super()._dang_mau()
        return self.TU_THE_DUNG + self.muc_buoc * (q - self.TU_THE_DUNG)

    def _lenh_de_cham(self):
        return self.lenh * self.muc_buoc

    def _bien_do_ai(self):
        return self.BIEN_DO * self.muc_buoc

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed)
        bat_dau_dung = self.BAT_DAU_DUNG if self.BAT_DAU_DUNG is not None else self.np_random.random() < 0.25
        self.muon_dung = bool(bat_dau_dung)
        if self.muon_dung:
            self.lenh = np.array([self.TOC_DO[0], 0.0])
            self.lenh_dich = self.lenh.copy()
            self.muc_buoc = 0.0
        else:
            self.muc_buoc = 1.0
        if self.BAT_DAU_DUNG:
            self.t_doi_lenh = np.inf
        return self._quan_sat(), info

    def step(self, action):
        if self.t >= self.t_doi_lenh:
            self._chon_lenh_moi()
            self.t_doi_lenh = self.t + self.np_random.uniform(*self.DOI_LENH)
        if self.muon_dung:
            self.lenh_dich = np.array([self.TOC_DO[0], 0.0])
        buoc = self.TOC_DO_MUC_BUOC * self.dt
        self.muc_buoc += float(np.clip(self._muc_buoc_dich() - self.muc_buoc, -buoc, buoc))
        b = self.muc_buoc

        obs, reward, nga, cut, info = super().step(action)

        cham = self._cham_dat()
        reward -= (1 - b) * self._thuong_nhip_cuoi
        reward += (1 - b) * 1.0 * float(cham.all())
        if b < 1:
            reward -= (1 - b) * 0.5 * float(np.linalg.norm(self._van_toc_ban_chan(), axis=1).sum())
        info["muc_buoc"] = b
        return obs, reward, nga, cut, info

    def _van_toc_ban_chan(self):
        import mujoco
        out = []
        for g in self.id_ban_chan:
            v6 = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, g, v6, 0)
            out.append(v6[3:5])
        return np.array(out)


def tao_moi_truong():
    return gym.wrappers.TimeLimit(RobotDungDiQuay(), max_episode_steps=1000)


def transfer_from_steer(model, env):
    """Chep bo nao steer (53 so quan sat) vao bo nao moi (54 so). So moi (muc buoc) bat dau
    voi trong so 0: luc dau robot cu xu y nhu steer, roi tu hoc y nghia cua muc buoc."""
    from stable_baselines3 import PPO
    cu = PPO.load(os.path.join(THU_MUC, "ppo_lai"), device="cpu",
                  custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    nao_cu, nao_moi = cu.policy.state_dict(), model.policy.state_dict()
    for ten in nao_moi:
        w_cu, w_moi = nao_cu[ten], nao_moi[ten].clone()
        if w_cu.shape == w_moi.shape:
            w_moi = w_cu.clone()
        else:
            w_moi.zero_()
            w_moi[:, :53] = w_cu
        nao_moi[ten] = w_moi
    model.policy.load_state_dict(nao_moi)
    with open(os.path.join(THU_MUC, "chuan_hoa_lai.pkl"), "rb") as f:
        cu_chuan_hoa = pickle.load(f)
    env.obs_rms.mean[:53] = cu_chuan_hoa.obs_rms.mean
    env.obs_rms.var[:53] = cu_chuan_hoa.obs_rms.var
    env.obs_rms.mean[53], env.obs_rms.var[53] = 0.6, 0.2
    env.obs_rms.count = 1e5
    print("Da chep bo nao tu steer, hoc tiep tu do.")


def huan_luyen(tong_so_buoc=6_000_000):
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
    transfer_from_steer(model, env)
    luu = CheckpointCallback(save_freq=250_000, save_path=os.path.join(THU_MUC, "luu_dung_di_quay"),
                             name_prefix="ppo_ddq", save_vecnormalize=True)
    model.learn(total_timesteps=tong_so_buoc, tb_log_name="dung_di_quay", callback=luu)
    model.save(os.path.join(THU_MUC, "ppo_dung_di_quay"))
    env.save(os.path.join(THU_MUC, "chuan_hoa_dung_di_quay.pkl"))
    print("Xong! Da luu ppo_dung_di_quay.zip va chuan_hoa_dung_di_quay.pkl")


def _goc_lech(a, b):
    """a - b, dua ve khoang (-pi, pi]"""
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def xem(ten_mo_hinh="ppo_dung_di_quay", ten_chuan_hoa="chuan_hoa_dung_di_quay.pkl"):
    import mujoco, mujoco.viewer
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    RobotDungDiQuay.BAT_DAU_DUNG = True
    venv = DummyVecEnv([RobotDungDiQuay])
    venv = VecNormalize.load(os.path.join(THU_MUC, ten_chuan_hoa), venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(os.path.join(THU_MUC, ten_mo_hinh), device="cpu",
                     custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    env = venv.envs[0].unwrapped
    env.BU_RE = True

    lenh = np.array([0.3, 0.0])
    tt = {"dung": True, "che_do": "DUNG YEN", "quay_dau": None, "dung_sau_quay": False,
          "huong_giu": None, "toc_do_cu": 0.5}
    huong = {"loc": 0.0}

    def doi_lenh(phim):
        if phim == "space":
            lenh[:] = [0.3, 0.0]
            tt.update(dung=True, che_do="DUNG YEN", quay_dau=None, huong_giu=None)
        elif phim == "len":
            if not tt["dung"] and tt["che_do"] == "DI THANG":
                lenh[0] = min(lenh[0] + 0.1, 0.7)
            else:
                lenh[0] = 0.5
            lenh[1] = 0.0
            tt.update(dung=False, che_do="DI THANG", quay_dau=None, huong_giu=huong["loc"])
        elif phim == "xuong":
            if not tt["dung"]:
                tt["toc_do_cu"] = lenh[0]
            tt.update(dung_sau_quay=tt["dung"], dung=False, che_do="QUAY DAU",
                      quay_dau=huong["loc"] + np.pi, huong_giu=None)
            lenh[0] = 0.3
        elif phim in ("trai", "phai"):
            dau = 1.0 if phim == "trai" else -1.0
            if tt["dung"]:
                lenh[0] = 0.3
            lenh[1] = dau * (0.4 if lenh[1] * dau >= 0.3 else 0.3)
            tt.update(dung=False, che_do="RE TRAI" if dau > 0 else "RE PHAI", quay_dau=None, huong_giu=None)
        else:
            return
        print(f"{tt['che_do']}: toc do {0 if tt['dung'] else lenh[0]:.1f} m/s, re {lenh[1]:+.1f} rad/s")

    ma_glfw = {32: "space", 265: "len", 264: "xuong", 263: "trai", 262: "phai"}
    ky_tu = {" ": "space", "w": "len", "s": "xuong", "a": "trai", "d": "phai"}

    print("LAI ROBOT (bam, khong can giu). Luc dau robot DUNG YEN.")
    print("  Space        : dung lai")
    print("  mui ten LEN  : di thang (bam them: nhanh hon)")
    print("  mui ten XUONG: quay dau 180 do (vong sang trai). Dang dung thi quay xong lai dung")
    print("  TRAI / PHAI  : re (bam 2 lan: re gat hon)")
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
                            tt.update(quay_dau=None, dung=True, che_do="DUNG YEN")
                        else:
                            lenh[0] = tt["toc_do_cu"]
                            tt.update(quay_dau=None, che_do="DI THANG", huong_giu=tt["quay_dau"])
                    else:
                        lenh[1] = float(np.clip(1.5 * con, 0.1, 0.4))
                elif tt["huong_giu"] is not None and not tt["dung"]:
                    lenh[1] = float(np.clip(1.0 * (tt["huong_giu"] - huong["loc"]), -0.2, 0.2))
                env.muon_dung = tt["dung"]
                env.lenh_dich = lenh.copy()
                obs = venv.normalize_obs(env._quan_sat()[None])
                action, _ = model.predict(obs, deterministic=True)
                _, _, done, info = venv.step(action)
                if done[0]:
                    print("--- Robot nga, bat dau lai (dung yen) ---")
                    lenh[:] = [0.3, 0.0]
                    tt.update(dung=True, che_do="DUNG YEN", quay_dau=None, huong_giu=None)
                    huong_cu, da_quay, huong["loc"] = env._huong_mat(), 0.0, 0.0
                huong_moi = env._huong_mat()
                da_quay += np.degrees(_goc_lech(huong_moi, huong_cu))
                huong_cu = huong_moi
                a = env.dt / env.CHU_KY
                huong["loc"] = (1 - a) * huong["loc"] + a * np.radians(da_quay)
                if hasattr(v, "set_texts"):
                    them = (f" (con {np.degrees(tt['quay_dau'] - huong['loc']):.0f} do)"
                            if tt["quay_dau"] is not None else "")
                    b = env.muc_buoc
                    v.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                 "Che do\nMuc buoc\nToc do\nRe\nDa quay",
                                 f"{tt['che_do']}{them}\n{b:.2f}\n{env.lenh[0] * b:.2f} m/s\n"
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
