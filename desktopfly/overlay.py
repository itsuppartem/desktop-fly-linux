"""X11 helpers: always-on-top, click-through, sticky on all workspaces."""

from __future__ import annotations


def configure_overlay_window(pyglet_window, click_through: bool = True) -> None:
    xids = []
    for attr in ("_window", "_view"):
        v = getattr(pyglet_window, attr, None)
        if isinstance(v, int) and v > 0:
            xids.append(v)
    if not xids:
        return
    try:
        from Xlib import X, Xatom, display
        from Xlib.ext import shape
        from Xlib.protocol import event
    except Exception:
        return
    try:
        d = display.Display()
        if click_through and not d.has_extension("SHAPE"):
            d.close()
            return
        root = d.screen().root
        net_state = d.intern_atom("_NET_WM_STATE")
        type_atom = d.intern_atom("_NET_WM_WINDOW_TYPE")
        notification = d.intern_atom("_NET_WM_WINDOW_TYPE_NOTIFICATION")
        utility = d.intern_atom("_NET_WM_WINDOW_TYPE_UTILITY")
        wtype = notification if click_through else utility

        for xid in xids:
            win = d.create_resource_object("window", xid)
            data = [
                1,
                d.intern_atom("_NET_WM_STATE_ABOVE"),
                d.intern_atom("_NET_WM_STATE_STICKY"),
                d.intern_atom("_NET_WM_STATE_SKIP_TASKBAR"),
                0,
            ]
            ev = event.ClientMessage(window=win, client_type=net_state, data=(32, tuple(data)))
            root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            try:
                win.change_property(type_atom, Xatom.ATOM, 32, [wtype])
            except Exception:
                pass
            if click_through:
                try:
                    # Empty input region: mouse goes to windows underneath.
                    win.shape_rectangles(shape.SO.Set, shape.SK.Input, 0, 0, 0, [])
                except Exception:
                    try:
                        win.shape_mask(shape.SO.Set, shape.SK.Input, 0, 0, X.NONE)
                    except Exception:
                        pass
        d.flush()
        d.close()
    except Exception:
        pass
