import math

class P2Quantile:
    def __init__(self, q: float):
        if not (0.0 < q < 1.0):
            raise ValueError("q must be in (0,1)")
        self.q = q
        self.n = 0
        self.initial = []
        self.np = [0.0]*5
        self.ni = [0]*5
        self.dn = [0.0]*5
        self.qi = [0.0]*5

    def add(self, x: float):
        self.n += 1
        if len(self.initial) < 5:
            self.initial.append(float(x))
            if len(self.initial) == 5:
                self.initial.sort()
                self.qi = self.initial[:]
                self.ni = [1,2,3,4,5]
                self.np = [1.0, 1.0 + 2*self.q, 1.0 + 4*self.q, 3.0 + 2*self.q, 5.0]
                self.dn = [0.0, self.q/2.0, self.q, (1.0+self.q)/2.0, 1.0]
            return

        if x < self.qi[0]:
            self.qi[0] = float(x); k = 0
        elif x < self.qi[1]:
            k = 0
        elif x < self.qi[2]:
            k = 1
        elif x < self.qi[3]:
            k = 2
        elif x < self.qi[4]:
            k = 3
        else:
            self.qi[4] = float(x); k = 3

        for i in range(5):
            if i >= k+1:
                self.ni[i] += 1
        for i in range(5):
            self.np[i] += self.dn[i]

        for i in (1,2,3):
            d = self.np[i] - self.ni[i]
            if (d >= 1 and self.ni[i+1]-self.ni[i] > 1) or (d <= -1 and self.ni[i]-self.ni[i-1] > 1):
                di = int(math.copysign(1, d))
                qhat = self._parabolic(i, di)
                if self.qi[i-1] < qhat < self.qi[i+1]:
                    self.qi[i] = qhat
                else:
                    self.qi[i] = self._linear(i, di)
                self.ni[i] += di

    def value(self):
        if len(self.initial) < 5:
            if not self.initial:
                return None
            s = sorted(self.initial)
            idx = int(round((len(s)-1)*self.q))
            return float(s[idx])
        return float(self.qi[2])

    def _parabolic(self, i, d):
        n0, n1, n2 = self.ni[i-1], self.ni[i], self.ni[i+1]
        q0, q1, q2 = self.qi[i-1], self.qi[i], self.qi[i+1]
        return q1 + d/(n2-n0)*((n1-n0+d)*(q2-q1)/(n2-n1) + (n2-n1-d)*(q1-q0)/(n1-n0))

    def _linear(self, i, d):
        return self.qi[i] + d*(self.qi[i+d]-self.qi[i])/(self.ni[i+d]-self.ni[i])
