; The program says WHAT to compute. It never mentions a chip.
(def axpy (fn (a x y) (perform add (perform mul (perform splat a) x) y)))

(def map2 (fn (f xs ys)
  (if (null? xs) (empty)
      (cons (f (head xs) (head ys)) (map2 f (tail xs) (tail ys))))))

; Target 1: run it right here, on lists
(print (handle (axpy 3 (list 1 2 3 4) (list 10 20 30 40))
  (splat (a resume) (resume (list a a a a)))
  (mul (p q resume) (resume (map2 * p q)))
  (add (p q resume) (resume (map2 + p q)))))

; Target 2: the same program, emitted as C with 4-lane SIMD
(def body (handle (axpy "a" "x" "y")
  (splat (a resume) (resume (+ "(v4){" (+ a (+ "," (+ a (+ "," (+ a (+ "," (+ a "}"))))))))))
  (mul (p q resume) (resume (+ "(" (+ p (+ " * " (+ q ")"))))))
  (add (p q resume) (resume (+ "(" (+ p (+ " + " (+ q ")"))))))))

(print "#include <stdio.h>")
(print "typedef int v4 __attribute__((vector_size(16)));")
(print (+ "v4 axpy(int a, v4 x, v4 y) { return " (+ body "; }")))
(print "int main(void) { v4 r = axpy(3, (v4){1,2,3,4}, (v4){10,20,30,40});")
(print "for (int i = 0; i < 4; i++) printf(\"%d \", r[i]); return 0; }")
