/-! Core proof for TAKEO-Symplectic-AI (Lean 4, core only). Scope: arithmetic core invariants as defined here; training and accuracy are empirical and outside the proof. -/
namespace Proof

structure Mat2 where
  a : Int
  b : Int
  c : Int
  d : Int
def det (m : Mat2) : Int := m.a * m.d - m.b * m.c
def shearX (k : Int) : Mat2 := ⟨1, k, 0, 1⟩
def shearY (k : Int) : Mat2 := ⟨1, 0, k, 1⟩
theorem det_shearX : det (shearX k) = 1 := by simp [det, shearX]
theorem det_shearY : det (shearY k) = 1 := by simp [det, shearY]

end Proof
