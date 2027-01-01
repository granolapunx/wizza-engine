'use strict';
// Run electron . --check-ui --motion-check in the isolated FrameTest profile.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

exports.run = async (win, note) => {
  const wc = win.webContents;
  const js = fn => wc.executeJavaScript('(' + fn.toString() + ')()');
  const check = async (label, fn) => {
    assert.equal(await js(fn),true,label);
    note('OK ' + label);
  };
  const settle = async () => {
    await js(() => {
      for (const a of document.getAnimations()) if (isFinite(a.effect.getTiming().iterations)) a.finish();
    });
    await wc.capturePage();
  };
  const media = value => wc.debugger.sendCommand('Emulation.setEmulatedMedia', {
    features:[{name:'prefers-reduced-motion',value}]
  });
  wc.debugger.attach();
  try {
    await media('no-preference');
    await js(() => {
      document.querySelector('[data-view=chat]').click();
      if (document.querySelector('#sidebar').inert) document.querySelector('#frameSidebar').click();
    });
    await settle();
    await check('sidebar leaves and becomes inert', () => {
      document.querySelector('#frameSidebar').click();
      const side = document.querySelector('#sidebar');
      return side.inert && side.getAnimations().some(a => a.transitionProperty === 'margin-left');
    });
    await settle();
    await js(() => document.querySelector('#frameSidebar').click());
    await settle();
    await check('Models page and sliding nav highlight', async () => {
      const tab = document.querySelector('#modelsTab');
      tab.click();
      await Promise.resolve();
      return tab.getAnimations({subtree:true}).some(a => a.effect.pseudoElement === '::before') &&
        document.querySelector('.lib-page').getAnimations().some(a => a.animationName === 'wz-rise');
    });
    await settle();
    await check('rapid navigation releases old highlights', async () => {
      for (const id of ['api','chat','xray','models']) {
        document.querySelector('[data-view='+id+']').click();
        await Promise.resolve();
      }
      await Promise.resolve();
      return !document.querySelector('.wz-selecting:not(.active)');
    });
    await settle();
    await js(() => {
      document.querySelector('.lib-switch button').click();
      document.querySelector('[data-family=qwen4]').click();
      document.querySelector('.lib-sources button').click();
      document.querySelector('#quantPicker button').click();
    });
    await settle();
    await check('replaced filter button staggers the new rows', () => {
      document.querySelector('.lib-sources button').click();
      const rows = [...document.querySelectorAll('.lib-row')].slice(0,3);
      return rows.length === 3 && rows.every((row,i) =>
        row.getAnimations().some(a => a.effect.getTiming().delay === i*24));
    });
    await settle();
    await check('quick Quant reopen retains focus and geometry', async () => {
      const trigger = document.getElementById('quantTrigger');
      trigger.click(); trigger.click(); trigger.click();
      const picker = document.getElementById('quantPicker');
      await new Promise(resolve => setTimeout(resolve,80));
      return picker.matches(':popover-open') && picker.offsetWidth > 0 && picker.contains(document.activeElement);
    });
    await js(() => document.querySelector('#quantPicker').hidePopover());
    await settle();
    await check('dismissed quant menu leaves the top layer', () =>
      !document.querySelector('#quantPicker').getClientRects().length);
    await new Promise(resolve => setTimeout(resolve,150));
    fs.writeFileSync(path.join(__dirname,'../build/frame-motion.png'),(await wc.capturePage()).toPNG());
    await check('model switch highlight interpolates between both tabs', async () => {
      const button=document.querySelector('.lib-switch button:last-child');
      button.click();
      await Promise.resolve();
      const anim=button.getAnimations({subtree:true}).find(a=>a.effect.pseudoElement==='::before');
      if (!anim) return false;
      anim.pause();
      const position = time => {
        anim.currentTime=time;
        return new DOMMatrix(getComputedStyle(button,'::before').transform).m41;
      };
      const start=position(0), middle=position(50), end=position(250);
      return start < middle && middle < end && start < -25 && Math.abs(end) < 1;
    });
    await settle();
    await js(() => {
      document.querySelector('.lib-switch button').click();
      document.querySelector('#preferencesTab').click();
    });
    await settle();
    await check('settings content switches', () => {
      const button = document.querySelector('.pref-rail [data-section]:not([aria-current])');
      button.click();
      return document.getElementById('pref-'+button.dataset.section).getAnimations().some(a => a.animationName === 'wz-rise');
    });
    await js(() => document.querySelector('[data-view=chat]').click());
    await settle();
    await check('quick panel opens', () => {
      document.querySelector('#quickToggle').click();
      return document.querySelector('#settings').getAnimations().some(a => a.animationName === 'wz-reveal');
    });
    await settle();
    await check('telemetry swaps in', () => {
      document.querySelector('#btnToggleTelemetry').click();
      return document.querySelector('#telemetryRail').getAnimations().some(a => a.animationName === 'wz-reveal');
    });
    await js(() => document.querySelector('#quickClose').click());
    await settle();
    await check('dialog motion', () => {
      const dialog=document.querySelector('#msgEditor');
      dialog.showModal();
      const hasScale=dialog.getAnimations().some(a=>a.transitionProperty==='scale');
      dialog.close();
      return hasScale;
    });
    await check('chat entry plays once through streaming changes', async () => {
      const list=document.querySelector('#messageList');
      const row=document.createElement('article');
      row.className='msg-card assistant'; row.dataset.msgId='qa-motion';
      list.append(row);
      await Promise.resolve();
      const first=row.getAnimations()[0];
      row.textContent='Streaming'; row.textContent+=' example';
      await Promise.resolve();
      const result=!!first && row.getAnimations().length===1 && row.getAnimations()[0]===first;
      row.remove();
      return result;
    });
    await js(() => document.querySelector('#modelsTab').click());
    await media('reduce');
    await new Promise(resolve => setTimeout(resolve,100));
    await check('reduced motion cancels active motion and suppresses new effects', async () => {
      document.querySelector('[data-view=api]').click();
      document.querySelector('#options').click();
      await Promise.resolve();
      return matchMedia('(prefers-reduced-motion: reduce)').matches &&
        !document.querySelector('.wz-selecting') && document.getAnimations().length===0;
    });
    await js(() => document.querySelector('[data-view=chat]').click());
  } finally {
    wc.debugger.detach();
  }
};
