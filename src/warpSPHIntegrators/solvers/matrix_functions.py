"""Matrix function evaluation and matrix-free Arnoldi projection."""


import torch


def operator_function(expr,Z,cache):
    """Evaluate a scalar entire-function expression on the same square operator."""
    n=Z.shape[0];I=torch.eye(n,dtype=Z.dtype,device=Z.device)
    if isinstance(expr,(int,float)):return expr*I
    op,*args=expr
    if op=='z':return Z
    if op=='phi':
        k,c=args;key=(k,c)
        if key not in cache:
            # Augmented-block exponential avoids cancellation near zero and the
            # unscaled Taylor overflow/cancellation of the historical driver.
            blocks=[]
            for i in range(k+1):
                blocks.append(torch.cat([c*Z if i==j==0 else I if j==i+1 else torch.zeros_like(Z)
                    for j in range(k+1)],dim=1))
            cache[key]=torch.matrix_exp(torch.cat(blocks,dim=0))[:n,k*n:(k+1)*n]
        return cache[key]
    if op=='pow':return torch.linalg.matrix_power(operator_function(args[0],Z,cache),args[1])
    values=[operator_function(a,Z,cache) for a in args]
    if op=='add':return sum(values,torch.zeros_like(Z))
    if op=='mul':
        value=I
        for v in values:value=value@v
        return value
    raise ValueError('Invalid operator expression')


def _arnoldi(matvec, v, m, tol):
    """Classic Arnoldi process for the matrix-free operator ``matvec`` built on
    the starting vector ``v`` -- the same Hessenberg construction as
    ``jfnk.gmres`` minus the restart / right-hand-side machinery (we only need the
    Krylov subspace and its Hessenberg projection, not a solve).

    Returns ``(V, H, norm_v, n_iter)``: ``V`` is the orthonormal Krylov basis
    (``len(V) >= n_iter``), ``H`` is the ``(m+1) x m`` Hessenberg projection with
    its first ``n_iter`` columns filled, ``norm_v = ||v||``, and ``n_iter`` the
    number of ``matvec`` applications. The residual ``H[n_iter, n_iter-1]`` is the
    Krylov residual, so the accuracy of the projected ``phi_k`` is readable from
    it.
    """
    norm_v = float(torch.linalg.norm(v))
    if norm_v == 0.0:
        return [], torch.zeros(0, 0, dtype=v.dtype, device=v.device), 0.0, 0
    m_eff = max(1, min(m, v.shape[0]))
    v0 = v / norm_v
    w0 = matvec(v0)
    scale = max(1.0, float(torch.linalg.norm(w0)))
    H = torch.zeros(m_eff + 1, m_eff, dtype=v.dtype, device=v.device)
    V = [v0]
    n_iter = 0
    for k in range(m_eff):
        w = w0 if k == 0 else matvec(V[k])
        n_iter = k + 1
        for i in range(k + 1):
            H[i, k] = torch.dot(w, V[i])
            w = w - H[i, k] * V[i]
        H[k + 1, k] = torch.linalg.norm(w)
        if float(H[k + 1, k]) < tol * scale:
            break
        V.append(w / H[k + 1, k])
    return V, H, norm_v, n_iter
