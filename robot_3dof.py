"""
ÖDEV0201 – 3-DoF RRR Planar Robot Kolu
Denavit-Hartenberg, İleri Kinematik, Ters Kinematik,
Jakobiyen / Singülerlik, Çalışma Alanı Analizi

Yazar  : [Öğrenci Adı Soyadı]
Tarih  : 2026

Robot  : RRR (Revolute-Revolute-Revolute) – Planar
Düzlem : XY  (pz ≡ 0)
L1=0.5 m  |  L2=0.4 m  |  L3=0.3 m
qᵢ ∈ [−π, π]  rad

Denklem numaraları rapordaki sıraya göre verilmiştir.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Robot Parametreleri
# ─────────────────────────────────────────────────────────────────────────────
L1 = 0.5   # Bağlantı 1 uzunluğu (m)
L2 = 0.4   # Bağlantı 2 uzunluğu (m)
L3 = 0.3   # Bağlantı 3 uzunluğu (m)

Q_MIN = -np.pi   # Mafsal alt limiti (rad)
Q_MAX =  np.pi   # Mafsal üst limiti (rad)

# ─────────────────────────────────────────────────────────────────────────────
# DH Dönüşüm Matrisi
# ─────────────────────────────────────────────────────────────────────────────
def dh_transform(a, alpha, d, theta):
    """
    Standart DH homojen dönüşüm matrisi Ai  (Denklem 1).

    Parametreler
    a     : baglanti uzunlugu  ai  (m)
    alpha : baglantu bukme acisi (rad)
    d     : eklem otelemesi  di  (m)
    theta : eklem donme acisi (rad)
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st*ca,  st*sa,  a*ct],
        [st,  ct*ca, -ct*sa,  a*st],
        [0.0,    sa,     ca,     d],
        [0.0,   0.0,    0.0,   1.0]
    ], dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Ileri Kinematik (FK)
# ─────────────────────────────────────────────────────────────────────────────
def fk(q):
    """
    DH zinciri ile ileri kinematik: T03 = A1*A2*A3  (Denklem 6).

    q : [q1, q2, q3]  mafsal acilari (rad)
    Donus -> T (4x4), p (3,), R (3x3)

    DH Tablosu (Tablo 1) - RRR planar:
      i | theta_i     | d_i | a_i | alpha_i
      1 | q1 (donme)  |  0  | L1  |    0
      2 | q2 (donme)  |  0  | L2  |    0
      3 | q3 (donme)  |  0  | L3  |    0
    """
    q1, q2, q3 = q
    A1 = dh_transform(a=L1, alpha=0.0, d=0.0, theta=q1)  # Denklem 3
    A2 = dh_transform(a=L2, alpha=0.0, d=0.0, theta=q2)  # Denklem 4
    A3 = dh_transform(a=L3, alpha=0.0, d=0.0, theta=q3)  # Denklem 5
    T  = A1 @ A2 @ A3                                      # Denklem 6
    return T, T[0:3, 3].copy(), T[0:3, 0:3].copy()


def fk_closed_form(q):
    """
    Kapali-form FK – dogrulama amacli  (Denklemler 7-10).

    px = L1*cos(q1) + L2*cos(q1+q2) + L3*cos(q1+q2+q3)
    py = L1*sin(q1) + L2*sin(q1+q2) + L3*sin(q1+q2+q3)
    pz = 0
    phi = q1 + q2 + q3
    """
    q1, q2, q3 = q
    phi = q1 + q2 + q3
    px  = L1*np.cos(q1) + L2*np.cos(q1+q2) + L3*np.cos(phi)
    py  = L1*np.sin(q1) + L2*np.sin(q1+q2) + L3*np.sin(phi)
    R   = np.array([[np.cos(phi), -np.sin(phi), 0.0],
                    [np.sin(phi),  np.cos(phi), 0.0],
                    [0.0,          0.0,         1.0]])
    return np.array([px, py, 0.0]), R


# ─────────────────────────────────────────────────────────────────────────────
# Ters Kinematik (IK) – Analitik
# ─────────────────────────────────────────────────────────────────────────────
def ik(x, y, phi):
    """
    RRR planar kol icin analitik IK  (Denklemler 11-17).

    Sistem redundant (3-DoF, 2 konum kisiti) -> phi serbest parametre.
    Her phi icin dirsek-yukari (+) ve dirsek-asagi (-) 2 cozum.

    Donus: gecerli cozumler listesi [(q1,q2,q3), ...]
    """
    xw = x - L3 * np.cos(phi)                                    # Denklem 11
    yw = y - L3 * np.sin(phi)                                    # Denklem 12
    cos_q2 = (xw**2 + yw**2 - L1**2 - L2**2) / (2.0*L1*L2)     # Denklem 13
    if np.abs(cos_q2) > 1.0:
        return []
    solutions = []
    for sign in [1.0, -1.0]:
        sin_q2 = sign * np.sqrt(max(0.0, 1.0 - cos_q2**2))      # Denklem 14
        q2v    = np.arctan2(sin_q2, cos_q2)                      # Denklem 15
        k1, k2 = L1 + L2*cos_q2, L2*sin_q2
        q1v    = np.arctan2(yw, xw) - np.arctan2(k2, k1)        # Denklem 16
        q3v    = phi - q1v - q2v                                  # Denklem 17
        # [-pi, pi] normalizasyonu
        q1v = np.arctan2(np.sin(q1v), np.cos(q1v))
        q2v = np.arctan2(np.sin(q2v), np.cos(q2v))
        q3v = np.arctan2(np.sin(q3v), np.cos(q3v))
        if Q_MIN <= q1v <= Q_MAX and Q_MIN <= q2v <= Q_MAX and Q_MIN <= q3v <= Q_MAX:
            solutions.append((q1v, q2v, q3v))
    return solutions


def ik_scan(x, y, n_phi=720):
    """
    phi in [-pi, pi] taramasi ile tum benzersiz IK cozumlerini toplar.
    Sistem redundant oldugu icin phi serbest parametredir.
    """
    found = []
    for phi in np.linspace(-np.pi, np.pi, n_phi, endpoint=False):
        for s in ik(x, y, phi):
            if not any(np.allclose(s, u, atol=1e-2) for u in found):
                found.append(s)
    return found


# ─────────────────────────────────────────────────────────────────────────────
# Jakobiyen ve Singulerlik
# ─────────────────────────────────────────────────────────────────────────────
def jacobian(q):
    """
    Geometrik Jakobiyen matrisi J (3x3)  (Denklem 19).

    xdot = J(q) * qdot   (Denklem 18)
    Singulerlik: det(J) = 0

    J = | -(L1*s1+L2*s12+L3*s123)  -(L2*s12+L3*s123)  -L3*s123 |
        |   L1*c1+L2*c12+L3*c123    L2*c12+L3*c123     L3*c123  |
        |         1                       1                1     |
    """
    q1, q2, q3 = q
    s1, c1     = np.sin(q1), np.cos(q1)
    s12, c12   = np.sin(q1+q2), np.cos(q1+q2)
    s123, c123 = np.sin(q1+q2+q3), np.cos(q1+q2+q3)
    return np.array([
        [-(L1*s1+L2*s12+L3*s123), -(L2*s12+L3*s123), -L3*s123],
        [ (L1*c1+L2*c12+L3*c123),  (L2*c12+L3*c123),  L3*c123],
        [  1.0,                     1.0,                1.0    ]
    ], dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Gorsellestirme Fonksiyonlari
# ─────────────────────────────────────────────────────────────────────────────
def plot_arm_config(q, filename="sekil1_kol_konfigurasyonu.png"):
    """Sekil 1 - Kol konfigurasyonu (q=[0, pi/4, pi/2])."""
    q1, q2, q3 = q
    p0 = np.array([0.0, 0.0])
    p1 = p0 + L1 * np.array([np.cos(q1), np.sin(q1)])
    p2 = p1 + L2 * np.array([np.cos(q1+q2), np.sin(q1+q2)])
    p3 = p2 + L3 * np.array([np.cos(q1+q2+q3), np.sin(q1+q2+q3)])

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
    ax.barh(-0.08, 1.8, height=0.04, left=-0.5, color='#888888', zorder=1)
    for xh in np.linspace(-0.45, 1.3, 10):
        ax.plot([xh, xh-0.05], [-0.08, -0.12], color='#888888', lw=1.2, zorder=1)
    ax.axhline(0, color='gray', lw=0.8, linestyle='--', alpha=0.5)
    ax.plot([p1[0], p1[0]+0.25], [p1[1]]*2, color='gray', lw=0.8, linestyle='--', alpha=0.5)
    ax.plot([p2[0], p2[0]+0.22], [p2[1]]*2, color='gray', lw=0.8, linestyle='--', alpha=0.5)
    ax.plot([p0[0],p1[0]], [p0[1],p1[1]], '-', color='#2563EB', lw=8, solid_capstyle='round', zorder=3)
    ax.plot([p1[0],p2[0]], [p1[1],p2[1]], '-', color='#16A34A', lw=8, solid_capstyle='round', zorder=3)
    ax.plot([p2[0],p3[0]], [p2[1],p3[1]], '-', color='#DC2626', lw=8, solid_capstyle='round', zorder=3)
    ax.text((p0[0]+p1[0])/2-0.05,(p0[1]+p1[1])/2+0.07,'L1=0.5 m',fontsize=10,color='#2563EB',fontweight='bold',ha='center')
    ax.text((p1[0]+p2[0])/2-0.08,(p1[1]+p2[1])/2+0.07,'L2=0.4 m',fontsize=10,color='#16A34A',fontweight='bold',ha='center',rotation=45)
    ax.text((p2[0]+p3[0])/2-0.10,(p2[1]+p3[1])/2+0.04,'L3=0.3 m',fontsize=10,color='#DC2626',fontweight='bold',ha='center',rotation=90)
    for pt, lbl in [(p0,'O'), (p1,'J1'), (p2,'J2')]:
        ax.add_patch(plt.Circle(pt, 0.038, color='white', ec='#1e293b', lw=2.5, zorder=5))
        ax.add_patch(plt.Circle(pt, 0.016, color='#1e293b', zorder=6))
        ax.text(pt[0]-0.06, pt[1]+0.06, lbl, fontsize=10, fontweight='bold',
                ha='center', va='bottom', color='#1e293b', zorder=7)
    ax.add_patch(plt.Circle(p3, 0.035, color='#F59E0B', ec='#92400E', lw=2.5, zorder=5))
    ax.text(p3[0]+0.07, p3[1]+0.05,
            f'Son Efektör (EE)\np = ({p3[0]:.4f}, {p3[1]:.4f}, 0) m',
            fontsize=10, fontweight='bold', color='#92400E',
            bbox=dict(boxstyle='round,pad=0.4', fc='#FEF3C7', ec='#F59E0B', lw=1.5),
            ha='left', va='bottom', zorder=8)
    ax.text(p0[0]+0.18, p0[1]+0.04, 'q1=0 deg', fontsize=11, color='#7C3AED', fontweight='bold')
    ax.add_patch(Arc(p1, 0.40, 0.40, angle=0, theta1=0, theta2=45, color='#7C3AED', lw=2, zorder=4))
    ax.text(p1[0]+0.24, p1[1]+0.08, 'q2=45 deg', fontsize=11, color='#7C3AED', fontweight='bold')
    ax.add_patch(Arc(p2, 0.32, 0.32, angle=0, theta1=45, theta2=135, color='#B45309', lw=2, zorder=4))
    ax.text(p2[0]-0.05, p2[1]+0.22, 'q3=90 deg', fontsize=11, color='#B45309', fontweight='bold')
    ax.annotate('', xy=(0.22,0), xytext=(0,0), arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax.annotate('', xy=(0,0.22), xytext=(0,0), arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    ax.text(0.24, 0, 'x', fontsize=11, fontweight='bold')
    ax.text(-0.04, 0.24, 'y', fontsize=11, fontweight='bold')
    phi = q1+q2+q3
    ax.annotate('', xy=(p3[0]+0.15*np.cos(phi), p3[1]+0.15*np.sin(phi)), xytext=p3,
                arrowprops=dict(arrowstyle='->', color='#DC2626', lw=2))
    ax.text(p3[0]+0.17*np.cos(phi)+0.02, p3[1]+0.17*np.sin(phi),
            'phi=135 deg', fontsize=10, color='#DC2626', fontweight='bold')
    ax.plot([p3[0]]*2, [0, p3[1]], ':', color='#6B7280', lw=1.2)
    ax.plot([0, p3[0]], [p3[1]]*2, ':', color='#6B7280', lw=1.2)
    ax.text(p3[0], -0.06, f'px={p3[0]:.4f} m', fontsize=9, color='#6B7280', ha='center', va='top')
    ax.text(-0.09, p3[1], f'py={p3[1]:.4f} m', fontsize=9, color='#6B7280', ha='right', va='center')
    patches = [
        mpatches.Patch(color='#2563EB', label='Baglantu 1 (L1=0.5 m)'),
        mpatches.Patch(color='#16A34A', label='Baglantu 2 (L2=0.4 m)'),
        mpatches.Patch(color='#DC2626', label='Baglantu 3 (L3=0.3 m)'),
        mpatches.Patch(color='#F59E0B', label='Son Efektör'),
    ]
    ax.legend(handles=patches, loc='lower right', fontsize=9, framealpha=0.95)
    ax.set_xlim(-0.35, 1.05); ax.set_ylim(-0.18, 0.95)
    ax.set_xlabel('x (m)', fontsize=12); ax.set_ylabel('y (m)', fontsize=12)
    ax.set_title('Sekil 1. 3-DoF RRR Planar Robot - Kol Konfigurasyonu q=[0, 45, 90 derece]\n'
                 'Son Efektör: p=(0.5707, 0.4950, 0) m  |  Oryantasyon: phi=135 derece',
                 fontsize=11, fontweight='bold', pad=12)
    ax.set_aspect('equal'); ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  {filename} kaydedildi.")


def plot_workspace(n_samples=50_000, filename="sekil2_workspace.png"):
    """Sekil 2 - Calisma alani (Monte Carlo, 50000 orneklem)."""
    rng = np.random.default_rng(42)
    qs  = rng.uniform(Q_MIN, Q_MAX, (n_samples, 3))
    pxs = np.empty(n_samples); pys = np.empty(n_samples)
    for i, q in enumerate(qs):
        _, p, _ = fk(q)
        pxs[i] = p[0]; pys[i] = p[1]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pxs, pys, s=0.2, alpha=0.25, c='steelblue', linewidths=0)
    theta_c = np.linspace(0, 2*np.pi, 360)
    r_max = L1+L2+L3
    ax.plot(r_max*np.cos(theta_c), r_max*np.sin(theta_c),
            'r--', lw=1.8, label=f'r_max = {r_max} m  (Denklem 27)')
    ax.plot(0, 0, 'ks', ms=10, label='Taban (Orijin)')
    ax.set_xlabel('x (m)', fontsize=13); ax.set_ylabel('y (m)', fontsize=13)
    ax.set_title('Sekil 2. 3-DoF RRR Planar Robot - Calisma Alani\n'
                 'qi in [-pi, pi],  50000 Monte Carlo orneklem,  r_max=1.2 m',
                 fontsize=11, fontweight='bold')
    ax.set_aspect('equal'); ax.grid(True, linestyle='--', alpha=0.4)
    ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  {filename} kaydedildi.")


def plot_ik_solutions(tx, ty, solutions, filename="sekil3_ik_cozumleri.png"):
    """Sekil 3 - IK cozumlerinin gorsellestirmesi (ilk 5 konfigurasyon)."""
    colors = ['#2563EB','#DC2626','#16A34A','#F59E0B','#7C3AED']
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, (sol, color) in enumerate(zip(solutions[:5], colors)):
        q1s, q2s, q3s = sol
        pp1 = np.array([L1*np.cos(q1s), L1*np.sin(q1s)])
        pp2 = pp1 + np.array([L2*np.cos(q1s+q2s), L2*np.sin(q1s+q2s)])
        pp3 = pp2 + np.array([L3*np.cos(q1s+q2s+q3s), L3*np.sin(q1s+q2s+q3s)])
        lbl = (f'Cozum {i+1}: q=[{np.degrees(q1s):.0f}, '
               f'{np.degrees(q2s):.0f}, {np.degrees(q3s):.0f}] derece')
        ax.plot([0,pp1[0],pp2[0],pp3[0]], [0,pp1[1],pp2[1],pp3[1]],
                '-o', color=color, lw=2.5, ms=8, label=lbl)
    ax.plot(tx, ty, 'k*', ms=22, zorder=5, label=f'Hedef ({tx}, {ty}, 0) m')
    ax.plot(0, 0, 'ks', ms=12)
    ax.set_xlabel('x (m)', fontsize=13); ax.set_ylabel('y (m)', fontsize=13)
    ax.set_title('Sekil 3. Ters Kinematik Cozumleri\n'
                 f'Hedef: (x, y) = ({tx}, {ty}) m - 5 temsili konfigurasyon',
                 fontsize=11, fontweight='bold')
    ax.set_aspect('equal'); ax.grid(True, linestyle='--', alpha=0.4)
    ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
    ax.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    plt.savefig(filename, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  {filename} kaydedildi.")


def plot_singularity(filename="sekil4_singularite.png"):
    """Sekil 4 - det(J) vs q2 grafigi (q1=q3=0)."""
    q2_range = np.linspace(-np.pi, np.pi, 500)
    det_vals  = [np.linalg.det(jacobian([0.0, q2v, 0.0])) for q2v in q2_range]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.degrees(q2_range), det_vals, '#2563EB', lw=2.5)
    ax.axhline(0, color='#DC2626', linestyle='--', lw=2, label='det(J)=0  ->  Singular')
    ax.fill_between(np.degrees(q2_range), det_vals, 0,
                    where=np.array(det_vals)<0, alpha=0.15, color='#DC2626', label='Negatif bolge')
    ax.fill_between(np.degrees(q2_range), det_vals, 0,
                    where=np.array(det_vals)>0, alpha=0.15, color='#16A34A', label='Pozitif bolge')
    ax.axvline(0, color='#7C3AED', linestyle=':', lw=1.5, label='q2=0 (tam uzanmis)')
    ax.axvline(180, color='#F59E0B', linestyle=':', lw=1.5, label='q2=+-180 (tam bukumlu)')
    ax.axvline(-180, color='#F59E0B', linestyle=':', lw=1.5)
    ax.set_xlabel('q2 (derece)', fontsize=13); ax.set_ylabel('det(J)', fontsize=13)
    ax.set_title('Sekil 4. Jakobiyen Determinanti det(J) vs q2  (q1=q3=0)\n'
                 'Singulerlik: det(J)=0  ->  q2=0 veya q2=+-180 derece',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(filename, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  {filename} kaydedildi.")


# ─────────────────────────────────────────────────────────────────────────────
# Ana Program
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SEP = "=" * 65
    print(SEP)
    print("  3-DoF RRR PLANAR ROBOT - KINEMATIK ANALIZ")
    print(SEP)

    # DH Parametre Tablosu
    print("\n[1] DH Parametre Tablosu  (Tablo 1)")
    print(f"  {'Eklem':>5} {'theta_i':>16} {'d_i':>6} {'a_i':>6} {'alpha_i':>8} {'Tur':>7}")
    print("  " + "-"*52)
    for i, a in enumerate([L1, L2, L3], 1):
        print(f"  {i:>5}  {'q'+str(i)+' (degisken)':>16} {'0':>6} {a:>6} {'0':>8} {'Doner':>7}")

    # Bireysel DH Matrisleri
    q_test = [0.0, np.pi/4, np.pi/2]
    A1 = dh_transform(L1, 0.0, 0.0, q_test[0])
    A2 = dh_transform(L2, 0.0, 0.0, q_test[1])
    A3 = dh_transform(L3, 0.0, 0.0, q_test[2])
    print(f"\n[2] Bireysel DH Matrisleri  (q = [0, pi/4, pi/2])")
    print(f"\n  A1 (q1=0 derece) – Denklem 3:\n{np.round(A1,4)}")
    print(f"\n  A2 (q2=45 derece) – Denklem 4:\n{np.round(A2,4)}")
    print(f"\n  A3 (q3=90 derece) – Denklem 5:\n{np.round(A3,4)}")

    # Ileri Kinematik
    T, p_dh, R = fk(q_test)
    p_cf, _    = fk_closed_form(q_test)
    err_fk     = np.linalg.norm(p_dh - p_cf)
    print(f"\n[3] Ileri Kinematik  (T03 = A1*A2*A3,  Denklem 6)")
    print(f"\n  T03 – Denklem 20:\n{np.round(T,4)}")
    print(f"\n  Son efektör  (DH)        – Denklem 21: p = {np.round(p_dh,4)}")
    print(f"  Son efektör  (kapali-form)– Denklem 7-9: p = {np.round(p_cf,4)}")
    print(f"  Oryantasyon  phi = 135.0 derece  – Denklem 22")
    print(f"  DH <-> kapali-form fark: {err_fk:.2e} m  ->  "
          f"{'TUTARLI' if err_fk < 1e-10 else 'UYUMSUZ'}")

    # Ters Kinematik
    tx, ty = 0.8, 0.2
    r_target = np.sqrt(tx**2 + ty**2)
    r_max    = L1 + L2 + L3
    print(f"\n[4] Ters Kinematik  – Hedef: (x, y, z) = ({tx}, {ty}, 0.0) m")
    print(f"  [Not: z=0.1 planar kol kisiti (pz≡0) nedeniyle z=0.0 alinmistir]")
    print(f"  r_hedef = {r_target:.4f} m  <=  r_max = {r_max:.4f} m  ->  "
          f"{'Erisilebilir' if r_target <= r_max else 'Erisilemez'}")
    solutions = ik_scan(tx, ty, n_phi=720)
    print(f"  Benzersiz cozum sayisi: {len(solutions)}  (phi serbest parametre)")
    print(f"\n  {'#':>3}  {'q1 (deg)':>9}  {'q2 (deg)':>9}  {'q3 (deg)':>9}  {'Hata (m)':>10}")
    print("  " + "-"*48)
    for i, sol in enumerate(solutions[:5], 1):
        q1s, q2s, q3s = sol
        _, pv, _ = fk(sol)
        err = np.sqrt((pv[0]-tx)**2 + (pv[1]-ty)**2)
        print(f"  {i:>3}  {np.degrees(q1s):>9.2f}  {np.degrees(q2s):>9.2f}  "
              f"{np.degrees(q3s):>9.2f}  {err:>10.6f}")

    # Jakobiyen ve Singulerlik
    J   = jacobian(q_test)
    det = np.linalg.det(J)
    print(f"\n[5] Jakobiyen  (q = [0, pi/4, pi/2])  – Denklem 19")
    print(f"\n  J:\n{np.round(J,4)}")
    print(f"\n  det(J) = {det:.6f}  – Denklem 26")
    print(f"  Singuler: {'EVET' if abs(det)<1e-6 else 'HAYIR'}")
    print("  Singulerlik: q2=0 (uzanmis) veya q2=+-180 derece (bukumlu)")

    # Grafikler
    print(f"\n[6] Grafikler uretiliyor...")
    plot_arm_config(q_test)
    plot_workspace()
    plot_ik_solutions(tx, ty, solutions)
    plot_singularity()

    print(f"\n{SEP}")
    print("  Tum hesaplamalar tamamlandi.")
    print(SEP)
