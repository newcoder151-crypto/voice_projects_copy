from voice.dial.sender import UdpSender


def test_sends_the_message_as_given(receiver):
    sock, host, port = receiver
    sender = UdpSender(host, port)
    assert sender.send("018783987359") is True
    assert sock.recvfrom(1024)[0] == b"018783987359"
    sender.close()


def test_dedupe_window(receiver):
    _, host, port = receiver
    now = [100.0]
    sender = UdpSender(host, port, dedupe_seconds=5, clock=lambda: now[0])
    assert sender.send("01123") is True
    now[0] = 102.0
    assert sender.send("01123") is False
    assert sender.send("01456") is True
    now[0] = 106.0
    assert sender.send("01123") is True
    sender.close()


def test_forget_recent_allows_an_immediate_resend(receiver):
    _, host, port = receiver
    sender = UdpSender(host, port, dedupe_seconds=60, clock=lambda: 1.0)
    assert sender.send("01123") is True and sender.send("01123") is False
    sender.forget_recent()
    assert sender.send("01123") is True
    sender.close()


def test_dry_run_sends_nothing(receiver):
    sock, host, port = receiver
    sock.settimeout(0.2)
    sender = UdpSender(host, port, dry_run=True)
    assert sender.send("01123") is True
    try:
        sock.recvfrom(1024)
        raise AssertionError("a datagram was sent during a dry run")
    except OSError:
        pass
