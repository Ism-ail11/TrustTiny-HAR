from conformal.p2_quantile import P2Quantile

class StreamingConformal:
    def __init__(self, target_coverage: float = 0.90, hysteresis_margin: float = 0.01, bootstrap_min: int = 64):
        self.target_coverage = target_coverage
        self.alpha = 1.0 - target_coverage
        self.hysteresis_margin = hysteresis_margin
        self.bootstrap_min = bootstrap_min
        q = 1.0 - self.alpha/2.0
        self.q_conf = P2Quantile(q)
        self.q_trust = P2Quantile(q)
        self.n_seen = 0

    def update(self, ap: float, as_: float):
        self.n_seen += 1
        self.q_conf.add(float(ap))
        self.q_trust.add(float(as_))

    def thresholds(self):
        tau_p = self.q_conf.value()
        tau_s = self.q_trust.value()
        if tau_p is None or tau_s is None or self.n_seen < self.bootstrap_min:
            return 1.0, 0.0
        return float(tau_p), float(tau_s)

    def accept(self, max_prob: float, trust_score: float, prev_accepted: bool = False):
        ap = 1.0 - float(max_prob)
        as_ = float(trust_score)
        tau_p, tau_s = self.thresholds()
        if prev_accepted:
            ok_p = ap <= (tau_p + self.hysteresis_margin)
            ok_s = as_ <= (tau_s + self.hysteresis_margin)
        else:
            ok_p = ap <= tau_p
            ok_s = as_ <= tau_s
        return bool(ok_p and ok_s), ap, as_, tau_p, tau_s
