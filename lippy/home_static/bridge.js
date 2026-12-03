/* Lippy Home: bridge client (docs/HOME_API.md).
   JS -> Python: window.webkit.messageHandlers.lippy.postMessage({id, method, params})
   Python -> JS: lippyBridge._resolve(id, result, error) and lippyBridge._event(name, payload)
   Without window.webkit (a normal browser) calls go to window.LippyMock. */
(function () {
  "use strict";

  const pending = new Map();
  const handlers = new Map();
  let seq = 0;

  const native = !!(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.lippy);

  function dispatch(name, payload) {
    const set = handlers.get(name);
    if (!set) return;
    set.forEach((fn) => {
      try { fn(payload); } catch (e) { console.error("[lippy] handler for", name, "failed", e); }
    });
  }

  const bridge = {
    native,

    call(method, params) {
      params = params || {};
      if (!native) {
        if (!window.LippyMock) return Promise.reject({ code: "no_bridge", message: "Lippy isn't connected." });
        return window.LippyMock.call(method, params);
      }
      const id = "c" + ++seq + "-" + Date.now().toString(36);
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          if (pending.delete(id)) reject({ code: "timeout", message: `Lippy didn't answer (${method}).` });
        }, 30000);
        pending.set(id, { resolve, reject, timer });
        try {
          window.webkit.messageHandlers.lippy.postMessage({ id, method, params });
        } catch (e) {
          clearTimeout(timer);
          pending.delete(id);
          reject({ code: "post_failed", message: String(e) });
        }
      });
    },

    on(name, fn) {
      if (!handlers.has(name)) handlers.set(name, new Set());
      handlers.get(name).add(fn);
      return () => handlers.get(name).delete(fn);
    },

    _resolve(id, result, error) {
      const p = pending.get(id);
      if (!p) return;
      pending.delete(id);
      clearTimeout(p.timer);
      if (error) p.reject(error);
      else p.resolve(result);
    },

    _event(name, payload) {
      dispatch(name, payload);
    },
  };

  window.lippyBridge = bridge;
  if (!native && window.LippyMock) window.LippyMock.attach(dispatch);
})();
