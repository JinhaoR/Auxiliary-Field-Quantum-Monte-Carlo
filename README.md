# Auxiliary Field Quantum Monte Carlo

\begin{enumerate}
  \item Write $\hat H=\hat K+\hat V$, with $\hat K$ quadratic.
  \item Choose a single-particle basis and label its states
        (site, spin, and orbital).
  \item Choose $\Delta\tau=\beta/M$ and use the symmetric Trotter split.
  \item Find the matrix $k$ of $\hat K$ in this basis.
        Compute $T=e^{-\Delta\tau k/2}$ once.
  \item Choose an HS transformation for $\hat V$. For the field $x_\ell$
        on slice $\ell$, find its matrix $d_\ell(x_\ell)$ and form
        $V_\ell=e^{d_\ell(x_\ell)}$.
  \item Build $B_\ell=T V_\ell T$ and multiply
        $P[X]=B_M\cdots B_1$. Work in separate blocks if we have spin or orbital sectors.
  \item Use $W[X]=\det(I+P[X])$ for updates and
        $G[X]=(I+P[X])^{-1}$ for measurements.
\end{enumerate}