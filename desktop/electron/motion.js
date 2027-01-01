// Electron UI only. Listen to selection and card changes, never the token stream.
document.addEventListener('DOMContentLoaded', () => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const playing = new Set();
  const ease = 'cubic-bezier(.19,1,.32,1)';
  function play(node, frames, options = {}, cleanup) {
    if (reduced.matches) return;
    const animation = node.animate(frames, { duration: 270, easing: ease, ...options });
    playing.add(animation);
    const done = () => {
      playing.delete(animation);
      cleanup?.();
    };
    animation.finished.then(done, done);
    return animation;
  }
  reduced.addEventListener('change', () => {
    if (reduced.matches) for (const animation of playing) animation.cancel();
  });

  // Animate the highlight only. The real buttons and focus rings stay put.
  function track(group) {
    const selected = ':scope > button:is([aria-current="page"],[aria-pressed="true"],.active)';
    let prior = group.querySelector(selected), active;
    new MutationObserver(() => {
      const next = group.querySelector(selected);
      // Source and context filters can be rebuilt in-place by the host.
      const previous = prior?.isConnected ? prior :
        [...group.children].find(el => el.textContent === prior?.textContent);
      prior = next;
      if (reduced.matches || next === previous || !previous || !next) return;
      const a = previous.getBoundingClientRect(), b = next.getBoundingClientRect();
      if (!a.width || !b.width || !b.height || !a.height) return;
      active?.cancel();
      next.classList.add('wz-selecting');
      const from = 'translate(' + (a.x-b.x) + 'px,' + (a.y-b.y) + 'px) scale(' +
        (a.width/b.width) + ',' + (a.height/b.height) + ')';
      const animation = play(next, [{transform:from}, {transform:'none'}],
        {pseudoElement:'::before',duration:255}, () => {
          if (active === animation || prior !== next) next.classList.remove('wz-selecting');
        });
      active = animation;
    }).observe(group, {subtree:true,childList:true,attributes:true,attributeFilter:['aria-current','aria-pressed','class']});
  }
  document.querySelectorAll('#sidebar nav, .pref-rail nav, .pref-choice, .lib-switch, .lib-sources, #contextChoices')
    .forEach(track);

  const list = document.getElementById('messageList');
  let lastId = list.lastElementChild?.dataset.msgId;
  let session = window.wizzaUI.current().id;
  new MutationObserver(() => {
    const tail = list.lastElementChild, id = tail?.dataset.msgId;
    if (id === lastId) return;
    const previousId = lastId;
    lastId = id;
    const current = window.wizzaUI.current().id;
    const switched = current !== session;
    session = current;
    if (!id || reduced.matches || !list.closest('.view-pane.active')) return;
    if (switched && previousId) {
      // Switching threads replaces history in one go, regardless of thread length.
      play(list, [{opacity:.35, translate:'0 8px'}, {opacity:1, translate:'none'}], {duration:215});
      return;
    }
    const pair = tail.matches('.assistant') && tail.previousElementSibling?.matches('.user') &&
      tail.previousElementSibling.dataset.msgId !== previousId;
    const cards = pair ? [tail.previousElementSibling, tail] : [tail];
    cards.forEach((card, i) => play(card,
      [{opacity:0, translate:card.matches('.user') ? '6px 12px' : '0 10px'}, {opacity:1, translate:'none'}],
      {delay:i*55,fill:'backwards'}));
  }).observe(list, {childList:true});

  // The library also redraws on host updates. Stagger rows only on a user's filter change.
  document.addEventListener('click', event => {
    if (reduced.matches) return;
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    if (button.matches('.lib-refresh,#btnRefreshXray,#rescan')) {
      const icon = button.querySelector('svg');
      if (icon) play(icon, [{rotate:'0deg'}, {rotate:'360deg'}], {duration:490});
    }
    // A filter click can replace its button before the document handler runs.
    if (!event.composedPath().some(el => el.matches?.('.lib-switch,.lib-families,.lib-sources,#quantPicker'))) return;
    const rows = document.querySelectorAll('.lib-list > .lib-row:nth-child(-n+7)');
    rows.forEach((row,i) => play(row, [{opacity:0,translate:'0 9px'}, {opacity:1,translate:'none'}],
      {delay:i*24,duration:240,fill:'backwards'}));
  });
});
