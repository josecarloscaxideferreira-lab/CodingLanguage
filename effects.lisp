; the handler supplies the answer
(handle
  (do (def name (perform ask "name?"))
      (print (+ "hi " name)))
  (ask (prompt resume) (resume "Ada")))

; nested handlers: ask passes through the inner one
(print (handle
  (handle (+ (perform ask) (perform ask))
    (other (resume) (resume 0)))
  (ask (resume) (resume 21))))

; not resuming works like an exception
(print (handle (+ 1 (perform fail)) (fail (resume) "recovered")))

; resuming twice explores both choices
(print (handle (list (+ 10 (perform flip)))
  (flip (resume) (concat (resume 1) (resume 2)))))
