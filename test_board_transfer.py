"""Regression checks requiring the project Python environment."""
import unittest
import numpy as np

import demo
from grid_policy import ranks
from local_policy import D, neighbors
from connected_policy import component_features
from snake_env import SnakeEnv
from theta_teacher import PATH, CORNER, INNER


class BoardTransfer(unittest.TestCase):
    def test_order(self):
        for n in range(8, 25):
            order = ranks(n)
            period = n*n - n%2
            self.assertEqual(set(order),set(range(period)))
            mid = n//2
            reset = mid*(n+1)-2
            self.assertEqual(list(np.diff(order[reset-2:reset+1])), [1,1])
            for cell in range(n*n):
                adjacent = {order[pos] for pos in neighbors(n)[cell,::2] if pos<n*n}
                self.assertIn((order[cell]+1)%period,adjacent)
                self.assertIn((order[cell]-1)%period,adjacent)

    def test_original_geometry(self):
        order = ranks(15).reshape((15,15))
        self.assertEqual([order[p] for p in PATH+(CORNER,)],list(range(224)))
        self.assertEqual(order[INNER],order[CORNER])

    def test_area_and_tail_inputs(self):
        for n in (8,11,15,20):
            env, decide, _ = demo.load_policy(demo.parse_args(["--neural","--size",str(n)]))
            self.addCleanup(env.close)
            obs,_ = env.reset(seed=740000)
            for _ in range(600):
                body = np.zeros(n*n+1,np.int64)
                for i,(r,c) in enumerate(reversed(env.snake),1):
                    body[n*r+c] = i
                h,f = env.snake[0],env.food
                d = 2*((-1,0),(0,1),(1,0),(0,-1)).index(env.direction)
                x = np.empty(D+9)
                component_features(n,neighbors(n),body,1,h[0]*n+h[1],f[0]*n+f[1],d,x)
                np.testing.assert_array_equal(x[D:D+3],np.rint(obs[11:14]*n*n))
                np.testing.assert_array_equal(x[D+3:D+6],obs[14:17])
                np.testing.assert_array_equal(x[D+6:],obs[20:23])
                obs,_,term,trunc,_ = env.step(decide(obs))
                if term or trunc:
                    break

    def test_demo_models(self):
        for opts in ([], ["--forage"], ["--fast"], ["--neural","runs_research/tuned/123/best.npz"],
                     ["--neural","runs_research/neural/42/best.npz"]):
            for n in (8,15,20):
                env, decide, _ = demo.load_policy(demo.parse_args(opts+["--size",str(n)]))
                self.addCleanup(env.close)
                obs,_ = env.reset(seed=740000)
                self.assertIn(decide(obs), (0,1,2))
                self.assertEqual(env.timeout,n*n)


if __name__=="__main__":
    unittest.main()
