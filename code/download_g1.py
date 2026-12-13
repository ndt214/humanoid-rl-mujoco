
import os, urllib.request
import xml.etree.ElementTree as ET

THU_MUC = os.path.dirname(os.path.abspath(__file__))
NGUON = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_g1/"
DICH = os.path.join(THU_MUC, "unitree_g1")
KHOA = ("waist_", "shoulder_yaw", "wrist_")


def tai(ten):
    duong_dan = os.path.join(DICH, ten)
    if not os.path.exists(duong_dan):
        os.makedirs(os.path.dirname(duong_dan), exist_ok=True)
        urllib.request.urlretrieve(NGUON + ten, duong_dan)
    return duong_dan


def main():
    goc = ET.parse(tai("g1.xml")).getroot()
    luoi = sorted({m.get("file") for m in goc.iter("mesh")})
    for i, f in enumerate(luoi):
        print(f"\rTai luoi 3D {i + 1}/{len(luoi)}", end="")
        tai("assets/" + f)
    print()

    goc.find("compiler").set("meshdir", "unitree_g1/assets")
    for cha in goc.iter():
        for con in list(cha):
            if con.tag == "joint" and any(k in con.get("name", "") for k in KHOA):
                cha.remove(con)
    dong_co = goc.find("actuator")
    for a in list(dong_co):
        if any(k in a.get("joint", "") for k in KHOA):
            dong_co.remove(a)
    for tag in ("sensor", "keyframe"):
        for e in goc.findall(tag):
            goc.remove(e)
    for ben, ten in (("left", "ban_chan_trai"), ("right", "ban_chan_phai")):
        than_chan = next(b for b in goc.iter("body") if b.get("name") == f"{ben}_ankle_roll_link")
        next(g for g in than_chan.findall("geom") if g.get("class") == "foot").set("name", ten)
    ET.SubElement(goc, "visual").append(ET.fromstring('<headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1"/>'))
    tai_nguyen = goc.find("asset")
    tai_nguyen.append(ET.fromstring('<texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>'))
    tai_nguyen.append(ET.fromstring('<texture type="2d" name="o_vuong" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>'))
    tai_nguyen.append(ET.fromstring('<material name="mat_san" texture="o_vuong" texuniform="true" texrepeat="5 5" reflectance="0.2"/>'))
    the_gioi = goc.find("worldbody")
    the_gioi.insert(0, ET.fromstring('<geom name="san" size="0 0 0.05" type="plane" material="mat_san"/>'))
    the_gioi.insert(0, ET.fromstring('<light pos="1 0 3.5" dir="0 0 -1" directional="true"/>'))

    ET.ElementTree(goc).write(os.path.join(THU_MUC, "g1_model.xml"))

    import mujoco
    m = mujoco.MjModel.from_xml_path(os.path.join(THU_MUC, "g1_model.xml"))
    print(f"Xong: g1_model.xml, {m.nu} dong co, nang {sum(m.body_mass):.1f} kg")
    for i in range(m.nu):
        print(f"  {i:2d} {m.actuator(i).name}")


if __name__ == "__main__":
    main()
