from forecast import *

fit = Path(sys.argv[1])
verify(fit)
w = Windows(read_member("test"), True)
cp = torch.load(fit / "official_cnn.pt", map_location="cpu", weights_only=True)
net = TimeNet(cp["k"])
net.load_state_dict(cp["weights"])
net.eval()
n = 55
x, a = w.one([n], cp["center"].numpy(), cp["scale"].numpy(), False)
with torch.no_grad():
    pre = net.layers[0](x)[0].double().numpy()
    activation = np.maximum(pre, 0)
    z = net(x, a).softmax(1).numpy()
    assert np.allclose(z, np.load(fit / "official.npz")["cnn"][n], atol=1e-6)
    # Inspect the largest positive first-layer response, without using the answer.
    j, t = np.unravel_index(np.argmax(activation), activation.shape)
    weights = net.layers[0].weight[j].double().numpy()
    b = float(net.layers[0].bias[j])
    window = x[0, :, t : t + cp["k"]].double().numpy()
    values = weights * window
    i = np.argmax(np.abs(values.sum(1)))
    part = values[i].sum()
    assert abs(values.sum() + b - pre[j, t]) < 1e-4
    info = dict(
        kernel=int(j) + 1,
        n=cp["k"],
        sensor=COLS[i],
        start=int(w.age[n] - 11 + t),
        raw=w.x[n, t : t + cp["k"], i].astype(float).round(4),
        x=window[i],
        weights=weights[i],
        bias=b,
        channel=part,
        rest=values.sum() - part,
        total=pre[j, t],
        s4=w.x[n, -4:, 2].astype(float).round(2),
        result=z[0].cumsum()[:7].astype(float),
    )
    print(info)
    dump(Path(sys.argv[2]), info)
