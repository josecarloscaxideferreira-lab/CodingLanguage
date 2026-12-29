; The block is written ONCE. It names operations and never says how to carry them out.
(def ffn-block (fn (x)
  (do (def h    (perform norm x))
      (def up   (perform matmul h "up"))
      (def gate (perform matmul h "gate"))
      (def mix  (perform gated up gate))
      (def down (perform matmul mix "down"))
      (perform add x down))))
