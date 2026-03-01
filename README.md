# ÖDEV0201 — 3-DoF RRR Planar Robot Kolu: Kinematik Analiz

> **Ders:** Robotik Sistemler ve Algoritmalar  

---

## Robot Modeli

| Parametre | Değer |
|-----------|-------|
| Tip | RRR (Revolute-Revolute-Revolute) |
| Hareket düzlemi | XY (planar) |
| L₁ | 0.5 m |
| L₂ | 0.4 m |
| L₃ | 0.3 m |
| Mafsal limitleri | qᵢ ∈ [−π, π] rad |

---

## Ödev Adımları ve Karşılıkları

### 1. DH Modeli
Denavit-Hartenberg parametreleri belirlendi. Tüm α = 0 ve d = 0 olduğundan hareket saf XY düzleminde gerçekleşir. A₁, A₂, A₃ matrisleri ayrı ayrı türetildi.

| Eklem | θᵢ | dᵢ | aᵢ | αᵢ |
|-------|-----|-----|-----|-----|
| 1 | q₁ | 0 | 0.5 m | 0 |
| 2 | q₂ | 0 | 0.4 m | 0 |
| 3 | q₃ | 0 | 0.3 m | 0 |

### 2. İleri Kinematik (FK)
```
px = L1·cos(q1) + L2·cos(q1+q2) + L3·cos(q1+q2+q3)
py = L1·sin(q1) + L2·sin(q1+q2) + L3·sin(q1+q2+q3)
φ  = q1 + q2 + q3
```
Test: q = [0, π/4, π/2] → **p = (0.5707, 0.4950, 0) m**, φ = 135°

### 3. Ters Kinematik (IK)
Analitik çözüm — bilek konumu (wrist position) yöntemi:
1. Bilek konumu: `xw = x − L3·cos(φ)`, `yw = y − L3·sin(φ)`
2. `cos(q2) = (xw²+yw²−L1²−L2²) / (2·L1·L2)`
3. `q1 = atan2(yw,xw) − atan2(L2·sin(q2), L1+L2·cos(q2))`
4. `q3 = φ − q1 − q2`

Hedef: (0.8, 0.2) m → **677 benzersiz çözüm** (sistem redundant, φ serbest parametre)

> **Not:** Ödevde z = 0.1 m verilmiştir. RRR planar kol yalnızca XY düzleminde hareket eder (pz ≡ 0); z = 0.1 bileşeni bu konfigürasyonla karşılanamaz. Hedef (0.8, 0.2, 0.0) m olarak ele alındı.

### 4. Çalışma Alanı
- **r_max** = L1 + L2 + L3 = **1.2 m**
- **r_min** = |L1 − L2 − L3| = **0 m**
- Annüler (halka) yapı, tüm çeyrekler erişilebilir
- Monte Carlo görselleştirme: 50.000 nokta

### 5. Teorik–Hesaplamalı Tutarlılık
- FK: DH zinciri ↔ kapalı-form farkı = 0.00e+00 m ✓
- IK: FK geri doğrulaması, tüm çözümler için hata < 10⁻⁶ m ✓
- Jakobiyen: q = [0, π/4, π/2] için det(J) = 0.1414 ≠ 0 (singüler değil) ✓

---

## Dosya Yapısı

```
robot-3dof/
├── robot_3dof.py            # Ana Python kodu (DH, FK, IK, Jakobiyen, Workspace)
├── robot_kinematik_rapor_merve.pdf   # rapor
├── README.md             
└── gorseller/
    ├── sekil1_kol_konfigurasyonu.png  # q=[0,π/4,π/2] kol çizimi
    ├── sekil2_workspace.png           # Çalışma alanı (Monte Carlo)
    ├── sekil3_ik_cozumleri.png        # IK çözümleri görselleştirme
    └── sekil4_singularite.png         # det(J) vs q₂ singülerlik analizi
```

---

## Kurulum ve Çalıştırma

```bash
# Bağımlılıklar
pip install numpy matplotlib pillow

# Tüm analizleri çalıştır (görseller otomatik oluşturulur)
python robot_3dof_rrr.py
```

### Beklenen çıktı:
```
3-DoF RRR PLANAR ROBOT – KİNEMATİK ANALİZ
──────────────────────────────────────────
▶ DH Parametre Tablosu
▶ Bireysel DH Matrisleri  (q = [0, π/4, π/2])
▶ İleri Kinematik
▶ Ters Kinematik  – Hedef: (0.8, 0.2)
▶ Jakobiyen ve Singülerlik
▶ Grafikler oluşturuluyor...
```

---

## Sonuçlar Özeti

| Analiz | Sonuç |
|--------|-------|
| FK test noktası | p = (0.5707, 0.4950, 0) m |
| FK oryantasyon | φ = 135° |
| IK hedef (0.8, 0.2) | 677 benzersiz çözüm |
| det(J) test noktası | 0.1414 (singüler değil) |
| Singülerlik koşulu | q₂ = 0 veya q₂ = ±π |
| Çalışma alanı | 0 ≤ r ≤ 1.2 m, annüler |

---

## Kaynaklar

[1] Craig JJ. Introduction to Robotics: Mechanics and Control. 3rd ed. Upper Saddle River: Prentice Hall; 2005.

[2] Siciliano B, Sciavicco L, Villani L, Oriolo G. Robotics: Modelling, Planning and Control. London: Springer; 2009.

[3] Denavit J, Hartenberg RS. A kinematic notation for lower-pair mechanisms based on matrices. J Appl Mech. 1955;22(2):215-221.

[4] Spong MW, Hutchinson S, Vidyasagar M. Robot Modeling and Control. New York: Wiley; 2006.

[5] Lynch KM, Park FC. Modern Robotics: Mechanics, Planning and Control. Cambridge: Cambridge University Press; 2017.

[6] Pieper DL. The Kinematics of Manipulators Under Computer Control [dissertation]. Stanford University; 1968.

[7] Nakamura Y, Hanafusa H. Inverse kinematic solutions with singularity robustness for robot manipulator control. J Dyn Syst Meas Control. 1986;108(3):163-171.

[8] Sciavicco L, Siciliano B. Modelling and Control of Robot Manipulators. 2nd ed. London: Springer; 2000.