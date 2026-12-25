"""Compare static HHO energy matrices using volume and boundary integration."""

import numpy as np
from hybrid import Face, basis, local_hodge, quadrature

def compare(height):
    vertices = np.array([[0., 0.], [1., 0.], [0., height]])
    xy, w = quadrature(vertices)
    z, gx, gy = basis(xy)
    G = (gx.T*w)@gx + (gy.T*w)@gy
    mean = w@z/w.sum()
    t, weights = np.polynomial.legendre.leggauss(4)
    t = (t+1)/2
    trace = np.column_stack([np.ones(4), np.sqrt(3)*(2*t-1)])
    faces, B, P, lengths = {}, [], [], []
    for i, a in enumerate(vertices):
        edge = vertices[(i+1)%3]-a
        length = np.linalg.norm(edge)
        normal = np.array([edge[1], -edge[0]])/length
        x = a+t[:, None]*edge
        v = weights*length/2
        faces[i] = Face(normal, x, v, trace, np.arange(2))
        z, gx, gy = basis(x)
        B.append((normal[0]*gx+normal[1]*gy).T @ (v[:, None]*trace))
        P.append((trace.T*v)@(z-mean)/length)
        lengths.extend([length, length])
    _, _, _, scale, *_, H = local_hodge([(i, 1) for i in faces], faces, 2)
    R = np.linalg.solve(G, np.hstack(B))
    S = np.eye(6)-np.vstack(P)@R
    def difference(tau):
        A = R.T@G@R + (S.T*(np.array(lengths)*tau))@S
        return np.linalg.norm(A-H)/np.linalg.norm(H)
    matched = difference(1/scale)
    face_scaled = difference(1/np.array(lengths))
    print(height, matched, face_scaled)
    if not (matched < 1e-11 and face_scaled > 1e-5):
        raise ArithmeticError("unexpected local matrix comparison")

if __name__ == "__main__":
    for height in (1., 0.25, 0.0625):
        compare(height)
