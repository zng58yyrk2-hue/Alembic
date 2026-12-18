"""Structural checks, synthetic DOM motion traces, and optional offline webpage screenshots."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import stat
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import browser_capture
from .sandbox import (SandboxResult, find_node_executable, node_sandbox_command, run_node_sandboxed,
                      _run_bounded_popen)

_LOG = logging.getLogger(__name__)

# Associate each synthetic verdict with its invocation. Seatbelt provides the isolation boundary
# because the probe and the candidate scripts share the Node process.
_DOM_HARNESS_TEMPLATE = r"""
(function() {
  const _fs = require('fs');
  const _createHash = require('crypto').createHash;
  const _verdictPath = __VERDICT_PATH_JSON__;
  const _nonce = __NONCE_JSON__;
  const html = __HTML_JSON__;
  const scripts = __SCRIPTS_JSON__;

  const elementsById = new Map();
  const allElements = [];
  const mutations = [];
  const realChanges = [];
  const lastValMap = new Map();
  const nanViolations = [];
  const canvasFrames = new Map();
  const lastCanvasFrames = new Map();
  const shaderErrors = new Set();
  let webglUsed = false;
  let canvasDrawCalls = 0;
  let canvasChanges = 0;
  let _elSeq = 1;
  const MAX_IMAGE_PIXELS = 4_000_000;

  function recordMutation(el, key, val) {
    const sv = String(val);
    if (/\bNaN\b|\bInfinity\b|-Infinity/.test(sv)) {
      nanViolations.push({ id: el.id || el.tagName, key, val: sv.slice(0, 120) });
    }
    mutations.push({ id: el.id || el.tagName, key, val: sv.slice(0, 120) });
    const k = String(el._uid) + ':' + key;
    if (lastValMap.get(k) !== sv) {
      lastValMap.set(k, sv);
      realChanges.push({ id: el.id || el.tagName, key, val: sv.slice(0, 120), k, named: Boolean(el.id) });
    }
  }

  function shaderProblem(source) {
    // Preserve line numbers. Comments and preprocessor directives are not GLSL expressions.
    const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\r\n]*/g, text => text.replace(/[^\r\n]/g, ' '));
    const body = code.replace(/^[ \t]*#[^\r\n]*/gm, text => ' '.repeat(text.length));
    const declared = new Set();
    const declarations = /\b(?:bool|int|uint|float|double|[biud]?vec[234]|mat[234](?:x[234])?)\s+(undefined|NaN|null)\b/g;
    for (const match of body.matchAll(declarations)) declared.add(match[1]);
    for (const match of code.matchAll(/^[ \t]*#[ \t]*define[ \t]+(undefined|NaN|null)\b/gm)) declared.add(match[1]);
    const errors = [];
    for (const match of body.matchAll(/\[object Object\]|\b(?:undefined|NaN|null)\b/g)) {
      if (declared.has(match[0]) || (match[0] === 'null' && /\.\s*$/.test(body.slice(0, match.index)))) continue;
      const line = body.slice(0, match.index).split(/\r\n|\r|\n/).length;
      errors.push(`ERROR: 0:${line}: '${match[0]}' : syntax error`);
      break;
    }
    if (!/\bvoid\s+main\s*\(\s*(?:void\s*)?\)\s*\{/.test(body)) {
      errors.push("ERROR: 0:1: '' : Missing main()");
    }
    return errors.join('\n');
  }

  function noteShaderError(log) {
    if (shaderErrors.size < 8) shaderErrors.add(log);
  }

  function shaderDiagnostic(shader) {
    const stage = shader.type === 'VERTEX_SHADER' || shader.type === 0x8B31 ? 'Vertex' : 'Fragment';
    return shader.log ? stage + ' shader: ' + shader.log : stage + ' shader is not compiled.';
  }

  function canvasContext(el, kind) {
    if (kind !== '2d') webglUsed = true;
    const draws = new Set(('clearRect fillRect strokeRect fill stroke fillText strokeText drawImage putImageData '
      + 'drawArrays drawElements drawArraysInstanced drawElementsInstanced clear blitFramebuffer').split(' '));
    const pathOps = new Set(('moveTo lineTo rect roundRect arc ellipse arcTo '
      + 'bezierCurveTo quadraticCurveTo closePath').split(' '));
    const transforms = new Set('translate rotate scale transform setTransform resetTransform'.split(' '));
    const noop = () => {};
    const object = () => ({});
    const state = { fillStyle: '#000000', strokeStyle: '#000000', globalAlpha: 1, lineWidth: 1,
      font: '10px sans-serif', globalCompositeOperation: 'source-over' };
    const stack = [];
    let path = [], transform = [], uniforms = {};
    const methods = {
      beginPath() { path = []; },
      save() { stack.push([Object.assign({}, state), transform.slice()]); },
      restore() {
        if (!stack.length) return;
        const [saved, matrix] = stack.pop();
        for (const key of Object.keys(state)) delete state[key];
        Object.assign(state, saved);
        transform = matrix;
      },
      setLineDash(parts) { state.lineDash = Array.from(parts); },
      getLineDash() { return state.lineDash || []; },
      measureText(text) { return { width: String(text).length * 6 }; },
      createLinearGradient: (...args) => gradient(args),
      createRadialGradient: (...args) => gradient(args),
      createConicGradient: (...args) => gradient(args),
      createPattern: (image, repeat) => ({ image: image.id || image.src || '', repeat, setTransform: noop }),
      createBuffer: object, createShader: object, createProgram: object, createTexture: object,
      createFramebuffer: object, createRenderbuffer: object, createVertexArray: object,
      getShaderParameter: () => true, getProgramParameter: () => true,
      getShaderInfoLog: () => '', getProgramInfoLog: () => '',
      getAttribLocation: () => 0, getUniformLocation: (_program, name) => name,
      getExtension: () => null, getContextAttributes: () => ({}),
    };
    if (kind === '2d') {
      // This simulator follows drawing commands and does not rasterize prior draws.
      const blankImageData = (w, h) => {
        const width = Math.abs(Math.trunc(w)), height = Math.abs(Math.trunc(h));
        const pixels = width * height;
        if (!Number.isFinite(pixels) || pixels < 1 || pixels > MAX_IMAGE_PIXELS) {
          throw new RangeError('ImageData size');
        }
        return { width, height, data: new Uint8ClampedArray(pixels * 4), colorSpace: 'srgb' };
      };
      methods.createImageData = (w, h) => h === undefined && w != null && typeof w === 'object'
        ? blankImageData(w.width, w.height) : blankImageData(w, h);
      methods.getImageData = (_x, _y, w, h) => blankImageData(w, h);
      methods.isPointInPath = methods.isPointInStroke = () => false;
    }
    function gradient(args) {
      const stops = [];
      return { args, stops, addColorStop: (at, color) => stops.push([at, color]) };
    }
    function describe(v) {
      if (v === null || typeof v !== 'object') return typeof v === 'number' && !Number.isFinite(v) ? String(v) : v;
      if (Array.isArray(v)) return v.slice(0, 64).map(describe);
      if (ArrayBuffer.isView(v) && typeof v.length === 'number') return Array.from(v.slice(0, 64), describe);
      return v.id || v.src || v._uid || v.constructor?.name || 'object';
    }
    // WebGL: enough of the real API for libraries such as Three.js to start, introspect simple uniforms (so a
    // moving scene shows up as changing uniform values between frames) and issue draw calls.
    const GL_TYPES = { float: 0x1406, vec2: 0x8B50, vec3: 0x8B51, vec4: 0x8B52, int: 0x1404, ivec2: 0x8B53,
      ivec3: 0x8B54, ivec4: 0x8B55, bool: 0x8B56, bvec2: 0x8B57, bvec3: 0x8B58, bvec4: 0x8B59, mat2: 0x8B5A,
      mat3: 0x8B5B, mat4: 0x8B5C, uint: 0x1405, uvec2: 0x8DC6, uvec3: 0x8DC7, uvec4: 0x8DC8, sampler2D: 0x8B5E,
      sampler3D: 0x8B5F, samplerCube: 0x8B60, sampler2DShadow: 0x8B62, sampler2DArray: 0x8DC1,
      sampler2DArrayShadow: 0x8DC4, samplerCubeShadow: 0x8DC5, isampler2D: 0x8DCA, usampler2D: 0x8DD2 };
    function shaderUniforms(sources) {
      const defines = {}, seen = new Map();
      for (const src of sources) {
        for (const m of src.matchAll(/^[ \t]*#define[ \t]+(\w+)[ \t]+(\d+)/gm)) defines[m[1]] = +m[2];
      }
      for (const src of sources) {
        const re = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?(\w+)\s+(\w+)\s*(?:\[\s*(\w+)\s*\])?\s*;/g;
        for (const m of src.matchAll(re)) {
          if (!(m[1] in GL_TYPES) || seen.has(m[2])) continue;
          const size = m[3] === undefined ? 1 : (/^\d+$/.test(m[3]) ? +m[3] : (defines[m[3]] || 1));
          seen.set(m[2], { name: m[3] === undefined ? m[2] : m[2] + '[0]', size, type: GL_TYPES[m[1]] });
        }
      }
      return [...seen.values()].slice(0, 512);
    }
    const webgl = {
      getParameter(p) {
        if (p === 'VERSION') return kind === 'webgl2' ? 'WebGL 2.0' : 'WebGL 1.0';
        if (p === 'SHADING_LANGUAGE_VERSION') return kind === 'webgl2' ? 'WebGL GLSL ES 3.00' : 'WebGL GLSL ES 1.0';
        if (p === 'VENDOR' || p === 'RENDERER') return 'qwen4-sim';
        if (p === 'VIEWPORT' || p === 'SCISSOR_BOX') return new Int32Array([0, 0, el.width || 300, el.height || 150]);
        if (typeof p === 'string' && p.startsWith('MAX_')) {
          return p.includes('TEXTURE_SIZE') ? 4096 : p.includes('IMAGE_UNITS') ? 64 : p.includes('VECTORS') ? 1024 : 16;
        }
        return null;
      },
      getShaderPrecisionFormat: () => ({ precision: 23, rangeMin: 127, rangeMax: 127 }),
      getSupportedExtensions: () => ['EXT_color_buffer_float', 'OES_texture_float_linear'],
      getExtension: name => (['EXT_color_buffer_float', 'OES_texture_float_linear'].includes(name) ? {} : null),
      getContextAttributes: () => ({ alpha: true, antialias: false, depth: true, stencil: false,
        premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: 'default' }),
      isContextLost: () => false,
      getError: () => 'NO_ERROR',
      checkFramebufferStatus: () => 'FRAMEBUFFER_COMPLETE',
      createShader: type => ({ type, src: '', compiled: false, log: '' }),
      createProgram: () => ({ shaders: [], uniforms: [], linked: false, log: '' }),
      shaderSource(shader, src) { if (shader) shader.src = String(src); },
      getShaderSource: shader => shader?.src || '',
      compileShader(shader) {
        if (!shader) return;
        shader.log = shaderProblem(shader.src);
        shader.compiled = !shader.log;
        if (shader.log) noteShaderError(shaderDiagnostic(shader));
      },
      getShaderParameter(shader, p) {
        return p === 'COMPILE_STATUS' || p === 0x8B81 ? Boolean(shader?.compiled) : true;
      },
      getShaderInfoLog(shader) { return shader?.log || ''; },
      attachShader(program, shader) { if (program && shader) program.shaders.push(shader); },
      linkProgram(program) {
        if (!program) return;
        const failed = program.shaders.filter(shader => !shader.compiled);
        program.linked = failed.length === 0;
        program.uniforms = program.linked ? shaderUniforms(program.shaders.map(s => s.src)) : [];
        program.log = failed.map(shader => {
          const log = shaderDiagnostic(shader);
          noteShaderError(log);
          return log;
        }).join('\n');
      },
      getProgramParameter(program, p) {
        if (p === 'ACTIVE_UNIFORMS') return program && program.uniforms ? program.uniforms.length : 0;
        if (p === 'ACTIVE_ATTRIBUTES') return 0;
        if (p === 'LINK_STATUS' || p === 'VALIDATE_STATUS' || p === 0x8B82 || p === 0x8B83) {
          return Boolean(program?.linked);
        }
        return true;
      },
      getProgramInfoLog: program => program?.log || '',
      getActiveUniform: (program, i) => (program && program.uniforms && program.uniforms[i]) || null,
      getActiveAttrib: () => null,
    };
    return new Proxy(state, { get(target, key) {
      if (key === 'canvas') return el;
      if (kind !== '2d' && key in webgl) return webgl[key];
      if (key in methods) return methods[key];
      if (key in target) return target[key];
      if (draws.has(key)) return (...args) => {
        canvasDrawCalls++;
        if (!canvasFrames.has(el)) canvasFrames.set(el, []);
        const commands = canvasFrames.get(el);
        const currentPath = key === 'fill' || key === 'stroke' ? path : [];
        if (commands.length < 8192) {
          const values = args.map(describe);
          const pixelWrite = kind === '2d' && key === 'putImageData';
          if (pixelWrite && args[0]?.data instanceof Uint8ClampedArray) {
            const { width, height, data } = args[0];
            if (data.byteLength > MAX_IMAGE_PIXELS * 4) throw new RangeError('ImageData size');
            values[0] = [width, height, _createHash('sha256').update(data).digest('hex')];
          }
          if (values.some(v => v === 'NaN' || v === 'Infinity' || v === '-Infinity')) {
            nanViolations.push({ id: el.id || el.tagName, key, val: values.join(',').slice(0, 120) });
          }
          // putImageData copies pixels directly, unaffected by the transform or styles.
          commands.push(JSON.stringify(pixelWrite ? [key, values] : [key, values, target, transform, currentPath, uniforms]));
        }
      };
      if (pathOps.has(key)) return (...args) => path.push([key, ...args.map(describe)]);
      if (transforms.has(key)) return (...args) => {
        if (key === 'setTransform' || key === 'resetTransform') transform = [];
        transform.push([key, ...args.map(describe)]);
      };
      if (kind !== '2d' && typeof key === 'string' && key.startsWith('uniform')) {
        return (name, ...args) => { uniforms[name] = args.map(describe); };
      }
      if (typeof key === 'string' && /^[A-Z_0-9]+$/.test(key)) return key;
      return noop;
    } });
  }

  function matchesSimple(el, simple) {
    const tag = /^(?:[a-z][\w:-]*|\*)/i.exec(simple);
    if (tag && tag[0] !== '*' && el.tagName !== tag[0].toUpperCase()) return false;
    let rest = tag ? simple.slice(tag[0].length) : simple;
    while (rest) {
      const token = /^(?:([#.])([\w-]+)|\[\s*([\w:-]+)\s*(?:([~|^$*]?=)\s*(?:"([^"]*)"|'([^']*)'|([^\]\s]+)))?\s*\])/.exec(rest);
      if (!token) return false;
      const [, type, name, attr, op, double, single, bare] = token;
      if (type === '#' && el.id !== name || type === '.' && !el.classList.contains(name)) return false;
      if (attr) {
        const actual = el.getAttribute(attr);
        const expected = double ?? single ?? bare;
        if (actual === null) return false;
        const comparisons = { '=': () => actual === expected, '~=': () => actual.split(/\s+/).includes(expected),
          '|=': () => actual === expected || actual.startsWith(expected + '-'),
          '^=': () => actual.startsWith(expected), '$=': () => actual.endsWith(expected),
          '*=': () => actual.includes(expected) };
        if (op && !comparisons[op]()) return false;
      }
      rest = rest.slice(token[0].length);
    }
    return true;
  }

  function queryAll(selector, root = null) {
    const groups = String(selector).match(/(?:\[[^\]]*\]|[^,[\]])+/g) || [];
    const chains = groups.map(group => group.trim().match(/(?:\[[^\]]*\]|[^\s>[\]])+|>/g) || []);
    function matches(el, chain, i) {
      if (!el || i < 0 || !matchesSimple(el, chain[i])) return false;
      if (i === 0) return true;
      if (chain[i - 1] === '>') return matches(el.parentNode, chain, i - 2);
      for (let p = el.parentNode; p; p = p.parentNode) {
        if (matches(p, chain, i - 1)) return true;
      }
      return false;
    }
    const scope = [];
    if (root) {
      const pending = root.children.slice().reverse();
      while (pending.length) {
        const child = pending.pop();
        scope.push(child);
        if (child.children) pending.push(...child.children.slice().reverse());
      }
    } else scope.push(...allElements);
    return scope.filter(el => chains.some(chain => matches(el, chain, chain.length - 1)));
  }

  function makeEl(tag, attrs = {}) {
    const listeners = new Map();
    const attrMap = new Map(Object.entries(attrs));
    const contexts = new Map();
    const styleObj = new Proxy({}, {
      get(t, k) {
        if (k === 'setProperty') return (name, val) => { const n = String(name); t[n] = String(val); recordMutation(el, 'style.' + n, val); };
        if (k === 'getPropertyValue') return (name) => (Object.prototype.hasOwnProperty.call(t, String(name)) ? t[String(name)] : '');
        if (k === 'removeProperty') return (name) => { const n = String(name); const old = Object.prototype.hasOwnProperty.call(t, n) ? t[n] : ''; delete t[n]; recordMutation(el, 'style.' + n, ''); return old; };
        return t[k];
      },
      set(t, k, v) { t[k] = String(v); recordMutation(el, 'style.' + String(k), v); return true; }
    });
    const classSet = new Set((attrs.class || '').split(/\s+/).filter(Boolean));
    let _text = '';
    const el = {
      _uid: _elSeq++,
      tagName: tag.toUpperCase(),
      nodeName: tag.toUpperCase(),
      id: attrs.id || '',
      value: attrs.value !== undefined ? String(attrs.value) : '1',
      min: attrs.min || '0',
      max: attrs.max || '10',
      step: attrs.step || '0.1',
      checked: false,
      disabled: false,
      innerHTML: '',
      style: styleObj,
      dataset: Object.fromEntries(Object.entries(attrs).filter(([k]) => k.startsWith('data-'))
        .map(([k, v]) => [k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase()), v])),
      width: Number(attrs.width || 300),
      height: Number(attrs.height || 150),
      children: [],
      childNodes: [],
      parentNode: null,
      classList: {
        add: (...c) => c.forEach(x => classSet.add(x)),
        remove: (...c) => c.forEach(x => classSet.delete(x)),
        toggle: (x, force = !classSet.has(x)) => force ? (classSet.add(x), true) : (classSet.delete(x), false),
        contains: (x) => classSet.has(x),
      },
      setAttribute(k, v) {
        const sv = String(v);
        attrMap.set(k, sv);
        if (k === 'id') { elementsById.delete(el.id); el.id = sv; elementsById.set(sv, el); }
        if (k === 'class') { classSet.clear(); sv.split(/\s+/).filter(Boolean).forEach(x => classSet.add(x)); }
        recordMutation(el, k, sv);
      },
      setAttributeNS(_ns, k, v) { el.setAttribute(k, v); },
      getAttribute(k) {
        if (k === 'id' && el.id) return el.id;
        if (k === 'class' && (classSet.size || attrMap.has(k))) return [...classSet].join(' ');
        return attrMap.has(k) ? attrMap.get(k) : null;
      },
      removeAttribute(k) {
        attrMap.delete(k);
        if (k === 'class') classSet.clear();
        if (k === 'id') { elementsById.delete(el.id); el.id = ''; }
      },
      appendChild(child) {
        if (child) {
          if (child.parentNode) child.parentNode.removeChild(child);
          child.parentNode = el;
          el.children.push(child);
          el.childNodes.push(child);
        }
        return child;
      },
      removeChild(child) {
        el.children = el.children.filter(c => c !== child);
        el.childNodes = el.childNodes.filter(c => c !== child);
        child.parentNode = null;
        return child;
      },
      insertBefore(child) { return el.appendChild(child); },
      addEventListener(ev, fn) { if (!listeners.has(ev)) listeners.set(ev, []); listeners.get(ev).push(fn); },
      removeEventListener(ev, fn) { if (listeners.has(ev)) listeners.set(ev, listeners.get(ev).filter(f => f !== fn)); },
      dispatchEvent(evObj) {
        const fns = listeners.get(evObj.type) || [];
        for (const fn of fns) fn.call(el, evObj);
        if (evObj.type === 'click' && typeof el.onclick === 'function') el.onclick(evObj);
        if (evObj.type === 'input' && typeof el.oninput === 'function') el.oninput(evObj);
        if (evObj.type === 'change' && typeof el.onchange === 'function') el.onchange(evObj);
      },
      click() { el.dispatchEvent({ type: 'click', target: el, preventDefault(){} }); },
      appendText(text) { _text += text; },
      querySelector(sel) { return queryAll(sel, el)[0] || null; },
      querySelectorAll(sel) { return queryAll(sel, el); },
      getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 }; },
      getBBox() { return { x: 0, y: 0, width: 100, height: 100 }; },
      getTotalLength() { return 100; },
      getPointAtLength(d) { return { x: d, y: 0 }; },
      getContext(kind) {
        if (el.tagName !== 'CANVAS' || !['2d', 'webgl', 'webgl2', 'experimental-webgl'].includes(kind)) return null;
        if (!contexts.has(kind)) contexts.set(kind, canvasContext(el, kind));
        return contexts.get(kind);
      },
    };
    Object.defineProperty(el, 'className', {
      get() { return [...classSet].join(' '); },
      set(v) { el.setAttribute('class', v); }
    });
    Object.defineProperty(el, 'textContent', {
      get() { return _text + el.children.map(c => c.textContent || '').join(''); },
      set(v) { _text = String(v); recordMutation(el, 'textContent', _text); }
    });
    Object.defineProperty(el, 'innerText', {
      get() { return el.textContent; },
      set(v) { _text = String(v); recordMutation(el, 'innerText', _text); }
    });
    Object.defineProperty(el, 'ownerDocument', { get() { return global.document; } });
    for (const name of ['setPointerCapture', 'releasePointerCapture', 'focus', 'blur']) {
      if (!(name in el)) el[name] = () => {};
    }
    if (!('hasPointerCapture' in el)) el.hasPointerCapture = () => false;
    if (!('getRootNode' in el)) el.getRootNode = () => global.document;
    allElements.push(el);
    if (el.id) elementsById.set(el.id, el);
    return el;
  }

  const voidTags = new Set('area base br col embed hr img input link meta param source track wbr'.split(' '));
  const stack = [];
  const markup = html.replace(/<!--[\s\S]*?-->/g, '')
    .replace(/(<(script|style)\b[^>]*>)[\s\S]*?(<\/\2\s*>)/gi, '$1$3');
  const tagRe = /<\/?([a-zA-Z][\w:-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>|<![^>]*>|([^<]+)/g;
  let m;
  while ((m = tagRe.exec(markup)) !== null) {
    const parent = stack[stack.length - 1];
    if (!m[1]) {
      if (parent && m[3]) parent.appendText(m[3]);
      continue;
    }
    const tag = m[1].toLowerCase();
    if (m[0].startsWith('</')) {
      const idx = stack.map(el => el.tagName).lastIndexOf(tag.toUpperCase());
      if (idx !== -1) stack.length = idx;
      continue;
    }
    const rawAttrs = m[2];
    const attrs = Object.create(null);
    const attrRe = /([\w:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      attrs[am[1]] = am[2] ?? am[3] ?? am[4] ?? '';
    }
    const el = makeEl(tag, attrs);
    if (parent) parent.appendChild(el);
    if (!voidTags.has(tag) && !/\/\s*$/.test(rawAttrs)) stack.push(el);
  }

  const rafQueue = [];
  let simTime = 0;
  let rafIdSeq = 1;
  const docListeners = new Map();

  global.window = global;
  global.self = global;
  global.innerWidth = 1024;
  global.innerHeight = 768;
  global.devicePixelRatio = 1;
  global.performance = { now: () => simTime };
  global.requestAnimationFrame = (cb) => {
    const id = rafIdSeq++;
    rafQueue.push({ id, cb });
    return id;
  };
  global.cancelAnimationFrame = (id) => {
    const idx = rafQueue.findIndex(x => x.id === id);
    if (idx >= 0) rafQueue.splice(idx, 1);
  };
  global.addEventListener = (ev, fn) => {
    if (!docListeners.has(ev)) docListeners.set(ev, []);
    docListeners.get(ev).push(fn);
  };
  global.removeEventListener = () => {};
  global.getComputedStyle = () => ({ getPropertyValue: () => '' });
  global.ResizeObserver = class { observe(){} disconnect(){} };
  class AudioParam {
    constructor(value) { this.value = value; }
    setValueAtTime(value) { this.value = value; return this; }
    linearRampToValueAtTime(value) { return this.setValueAtTime(value); }
    exponentialRampToValueAtTime(value) { return this.setValueAtTime(value); }
    setTargetAtTime(value) { return this.setValueAtTime(value); }
    setValueCurveAtTime(values) { return this.setValueAtTime(values[values.length - 1]); }
    cancelScheduledValues() { return this; }
    cancelAndHoldAtTime() { return this; }
  }
  function audioNode() {
    return {
      frequency: new AudioParam(440), gain: new AudioParam(1), detune: new AudioParam(0),
      Q: new AudioParam(1), delayTime: new AudioParam(0), pan: new AudioParam(0),
      playbackRate: new AudioParam(1), type: 'sine', fftSize: 2048,
      get frequencyBinCount() { return this.fftSize / 2; },
      connect: node => node, disconnect() {}, start() {}, stop() {}, setPeriodicWave() {},
      getByteTimeDomainData(values) { values.fill(128); },
      getByteFrequencyData(values) { values.fill(0); },
    };
  }
  global.AudioContext = global.webkitAudioContext = class {
    constructor() { this.destination = audioNode(); this.state = 'running'; this.sampleRate = 48000; }
    get currentTime() { return simTime / 1000; }
    resume() { this.state = 'running'; return Promise.resolve(); }
    suspend() { this.state = 'suspended'; return Promise.resolve(); }
    close() { this.state = 'closed'; return Promise.resolve(); }
    createGain() { return audioNode(); }
    createOscillator() { return audioNode(); }
    createBiquadFilter() { return audioNode(); }
    createBufferSource() { return audioNode(); }
    createAnalyser() { return audioNode(); }
    createDelay() { return audioNode(); }
    createStereoPanner() { return audioNode(); }
    createDynamicsCompressor() { return audioNode(); }
    createConvolver() { return audioNode(); }
    createWaveShaper() { return audioNode(); }
    createPeriodicWave() { return {}; }
    createBuffer(channels, length, sampleRate) {
      if (channels < 1 || length < 1 || channels * length > 2_000_000) throw new RangeError('AudioBuffer size');
      const data = Array.from({ length: channels }, () => new Float32Array(length));
      return { numberOfChannels: channels, length, sampleRate, duration: length / sampleRate,
        getChannelData: i => data[i] };
    }
  };

  global.document = {
    readyState: 'complete',
    body: queryAll('body')[0] || makeEl('body'),
    documentElement: queryAll('html')[0] || makeEl('html'),
    head: queryAll('head')[0] || makeEl('head'),
    getElementById(id) { return elementsById.get(id) || allElements.find(el => el.id === id) || null; },
    querySelector(sel) { return queryAll(sel)[0] || null; },
    querySelectorAll(sel) { return queryAll(sel); },
    createElement(tag) { return makeEl(tag); },
    createElementNS(_ns, tag) { return makeEl(tag); },
    createTextNode(t) { return { textContent: String(t) }; },
    addEventListener(ev, fn) {
      if (!docListeners.has(ev)) docListeners.set(ev, []);
      docListeners.get(ev).push(fn);
    },
    removeEventListener() {},
  };

  function advanceFrame() {
    canvasFrames.clear();
    simTime += 16.6667;
    for (const item of rafQueue.splice(0, rafQueue.length)) item.cb(simTime);
    for (const [el, commands] of canvasFrames) {
      const signature = _createHash('sha256').update(commands.join('\n')).digest('hex');
      if (signature !== lastCanvasFrames.get(el)) {
        if (lastCanvasFrames.has(el)) canvasChanges++;
        lastCanvasFrames.set(el, signature);
        recordMutation(el, 'canvas.draws', signature);
      }
    }
  }

  function playbackControls() {
    const buttons = queryAll('button, [role="button"], input[type="button"]');
    const labels = el => [el.id, el.className, el.textContent, el.getAttribute('value'),
      el.getAttribute('title'), el.getAttribute('aria-label'), el.getAttribute('data-action'),
      el.getAttribute('onclick')].join(' ').replace(/([a-z])([A-Z])/g, '$1 $2');
    const legacy = document.getElementById('btn-toggle');
    const timeline = buttons.filter(el => !/\b(?:menu|theme|mute|audio|sound|music)\b|音频|音訊|音效/i.test(labels(el))
      || /\b(?:animation|motion|timeline)\b|动画|動畫/i.test(labels(el)));
    const pause = timeline.find(el => /(?:\bpause(?:d)?\b|暂停|暫停|⏸)/i.test(labels(el)));
    const play = timeline.find(el => el !== pause && /(?:\b(?:play|resume)\b|播放|继续|繼續|▶)/i.test(labels(el)));
    const toggle = timeline.find(el => /\b(?:(?:play|animation|motion|run)[-_ ]*toggle|toggle[-_ ]*(?:play|animation|motion|run|btn|button))\b/i.test(labels(el)));
    return { pause: legacy || pause || toggle || play, resume: legacy || play || pause || toggle };
  }

  let verdict = null;
  try {
    for (const sc of scripts) {
      // Provide the browser-style environment without CommonJS arguments.
      const fn = new Function('require', 'process', 'module', 'exports', sc);
      fn(undefined, undefined, undefined, undefined);
    }
    for (const fn of (docListeners.get('DOMContentLoaded') || [])) fn({ type: 'DOMContentLoaded' });
    for (const fn of (docListeners.get('load') || [])) fn({ type: 'load' });

    const beforeRunningCount = mutations.length;
    const realBeforeRunning = realChanges.length;
    const distinctVals = new Set();
    for (let f = 0; f < 40; f++) {
      advanceFrame();
      for (let i = Math.max(0, mutations.length - 12); i < mutations.length; i++) {
        distinctVals.add(mutations[i].id + ':' + mutations[i].key + '=' + mutations[i].val);
      }
    }
    const runningMutations = mutations.length - beforeRunningCount;
    // What was animating before pause. A pause control has to stop these; a toast or the control's own label that
    // appears on click was never animating and does not count (12-12 run: two rounds spent guessing what moved).
    const moving = new Set(realChanges.slice(realBeforeRunning).map(c => c.k));

    // Test pause/resume control if present
    const controls = playbackControls();
    let pausedMutations = null;
    let pausedAllChanges = null;
    let resumedMutations = null;
    const pausedChanged = [];
    if (controls.pause) {
      controls.pause.click();
      // 1 frame settle after click, then measure 10 frames of real value changes while paused
      advanceFrame();
      const m0 = realChanges.length;
      for (let f = 0; f < 10; f++) advanceFrame();
      const stillMoving = realChanges.slice(m0).filter(c => moving.has(c.k));
      pausedMutations = stillMoving.length;
      pausedAllChanges = realChanges.length - m0;
      const counts = new Map();
      for (const c of stillMoving) {
        const tag = String(c.id).toLowerCase();
        const label = c.key === 'canvas.draws' ? (c.named ? 'canvas#' + c.id : 'canvas') + ' frames'
          : (c.named ? '#' + c.id : '<' + tag + '>') + ' ' + c.key;
        counts.set(label, (counts.get(label) || 0) + 1);
      }
      for (const [label, n] of counts) if (pausedChanged.length < 6) pausedChanged.push(label + ' x' + n);
      controls.resume.click();
      const m1 = realChanges.length;
      for (let f = 0; f < 10; f++) advanceFrame();
      resumedMutations = realChanges.length - m1;
    }

    for (const sid of ['speed-slider', 'gravity-slider']) {
      const sl = document.getElementById(sid);
      if (sl) {
        sl.value = '2.5';
        sl.dispatchEvent({ type: 'input', target: sl });
        sl.dispatchEvent({ type: 'change', target: sl });
      }
    }
    const resetBtn = document.getElementById('btn-reset');
    if (resetBtn) resetBtn.click();

    verdict = {
      nonce: _nonce,
      runtime_ok: true,
      total_mutations: mutations.length,
      running_mutations_40f: runningMutations,
      distinct_states: distinctVals.size,
      has_toggle: Boolean(controls.pause),
      paused_mutations_10f: pausedMutations,
      paused_all_changes_10f: pausedAllChanges,
      paused_changed: pausedChanged,
      resumed_mutations_10f: resumedMutations,
      nan_violations: nanViolations.slice(0, 10),
      raf_scheduled: rafIdSeq > 1,
      canvas_draw_calls: canvasDrawCalls,
      canvas_frame_changes: canvasChanges,
    };
  } catch (err) {
    verdict = {
      nonce: _nonce,
      runtime_ok: false,
      error: String(err && err.stack ? err.stack : err).slice(0, 800),
      nan_violations: nanViolations.slice(0, 10),
    };
  }
  verdict.webgl_used = webglUsed;
  verdict.webgl_shader_errors = [...shaderErrors];
  _fs.writeFileSync(_verdictPath, JSON.stringify(verdict), 'utf8');
})();
"""


def validate_html_svg(
    html: str,
    *,
    required_ids: List[str],
    required_substrings: List[str],
    forbidden_substrings: List[str],
    require_svg: bool = True,
    require_motion: bool = True,
    scope_html: Optional[str] = None,
) -> Dict[str, Any]:
    """Structural + XML + sandboxed Node syntax + anti-spoofing 40-frame DOM runtime validator.

    ``scope_html``: when the page was expanded with library code (local scripts inlined), the element-id and
    forbidden-substring rules look only at this text (the page and the model's own scripts), so a library's
    strings can neither satisfy an id nor trip the URL rule."""
    checks: Dict[str, bool] = {}
    details: Dict[str, Any] = {}
    scope = html if scope_html is None else scope_html

    for req_id in required_ids:
        checks[f"id:{req_id}"] = (f'id="{req_id}"' in scope) or (f"id='{req_id}'" in scope)
    for sub in required_substrings:
        checks[f"has:{sub}"] = (sub.lower() in html.lower())
    cleaned_html = scope.replace("http://www.w3.org/2000/svg", "")
    for forb in forbidden_substrings:
        checks[f"no:{forb}"] = (forb not in cleaned_html)

    svg_m = re.search(r"<svg\b.*?</svg>", html, flags=re.IGNORECASE | re.DOTALL)
    if svg_m:
        try:
            ET.fromstring(svg_m.group(0))
            checks["svg_xml_valid"] = True
        except Exception as exc:
            checks["svg_xml_valid"] = False
            details["svg_xml_error"] = str(exc)[:300]
    elif require_svg:
        checks["svg_xml_valid"] = False
        details["svg_xml_error"] = "missing <svg>...</svg>"

    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.IGNORECASE | re.DOTALL)
    styles = "\n".join(re.findall(r"<style\b[^>]*>(.*?)</style>", html, re.I | re.S))
    canvas = not require_svg and bool(re.search(r"<canvas\b", html, re.I))
    if not require_svg and not scripts and not canvas:
        if require_motion:
            names = set(re.findall(r"@(?:-webkit-)?keyframes\s+([\w-]+)\s*\{", styles, re.I))
            values = re.findall(r"(?:^|[;{])\s*animation(?:-name)?\s*:\s*([^;}]+)", styles, re.I)
            checks["css_animation_declared"] = any(names.intersection(re.findall(r"[\w-]+", v)) for v in values)
        details["css_validation"] = "Structural checks"
    elif not scripts:
        for k in ("js_syntax_valid", "js_runtime_ok", "js_dynamic_motion", "js_no_nan", "js_pause_works"):
            checks[k] = False
        details["js_error"] = "no <script> block"
    else:
        js_ok = True
        for sc in scripts:
            r = run_node_sandboxed(sc, check_only=True, timeout_s=6.0)
            if not r.ok:
                js_ok = False
                details["js_syntax_error"] = r.stderr[:400]
                break
        checks["js_syntax_valid"] = js_ok

        if js_ok:
            nonce = secrets.token_hex(16)
            with tempfile.TemporaryDirectory(prefix="qwen4_dom_") as tmpd:
                real_tmp = os.path.realpath(tmpd)
                verdict_file = Path(real_tmp) / f"v_{secrets.token_hex(8)}.json"
                script_file = Path(real_tmp) / "harness.js"
                fields = {"VERDICT_PATH": str(verdict_file), "NONCE": nonce, "HTML": html, "SCRIPTS": scripts}
                harness = re.sub(r"__(VERDICT_PATH|NONCE|HTML|SCRIPTS)_JSON__",
                                 lambda m: json.dumps(fields[m[1]]), _DOM_HARNESS_TEMPLATE)
                script_file.write_text(harness, encoding="utf-8")
                node = find_node_executable()
                env = {"PATH": "/usr/bin:/bin", "TMPDIR": real_tmp, "HOME": real_tmp}
                rr = SandboxResult(False, -1, "", "Node executable unavailable") if node is None else _run_bounded_popen(
                    node_sandbox_command(real_tmp, node) + [str(script_file)],
                    cwd=real_tmp,
                    env=env,
                    stdin_data=None,
                    timeout_s=8.0,
                    max_output_bytes=16384,
                )
                sim_data = None
                if rr.ok and verdict_file.exists():
                    try:
                        parsed = json.loads(_read_bounded_artifact(verdict_file, 16384))
                        if isinstance(parsed, dict) and parsed.get("nonce") == nonce:
                            sim_data = parsed
                    except (OSError, ValueError):
                        pass

            if isinstance(sim_data, dict) and sim_data.get("webgl_used") is True:
                shader_errors = sim_data.get("webgl_shader_errors")
                checks["webgl_shaders_compile"] = shader_errors == []
                if shader_errors:
                    details["webgl_shader_errors"] = shader_errors

            if isinstance(sim_data, dict) and sim_data.get("runtime_ok") is True:
                checks["js_runtime_ok"] = True
                checks["js_no_nan"] = (len(sim_data.get("nan_violations") or []) == 0)
                checks["js_dynamic_motion"] = bool(
                    sim_data.get("raf_scheduled")
                    and sim_data.get("running_mutations_40f", 0) > 0
                    and sim_data.get("distinct_states", 0) >= 2
                )
                if not require_svg:
                    if canvas:
                        checks["canvas_draws"] = sim_data.get("canvas_draw_calls", 0) > 0
                        checks["js_dynamic_motion"] = sim_data.get("canvas_frame_changes", 0) > 0
                    if not require_motion:
                        del checks["js_dynamic_motion"]
                # Enforce pause/resume when a playback control is present.
                if sim_data.get("has_toggle"):
                    pm = sim_data.get("paused_mutations_10f")
                    rm = sim_data.get("resumed_mutations_10f")
                    # Allow at most 1 button-label update during pause, or strictly fewer mutations than resumed
                    checks["js_pause_works"] = (pm is not None and rm is not None and pm <= 1 and rm > pm)
                else:
                    checks["js_pause_works"] = ("btn-toggle" not in required_ids)
                details["runtime_sim"] = {k: v for k, v in sim_data.items() if k != "nonce"}
            else:
                for k in ("js_runtime_ok", "js_no_nan", "js_dynamic_motion", "js_pause_works"):
                    checks[k] = False
                details["runtime_sim"] = sim_data or {"stderr": rr.stderr[:400]}
        else:
            for k in ("js_runtime_ok", "js_no_nan", "js_dynamic_motion", "js_pause_works"):
                checks[k] = False

    passed = all(checks.values())
    score = round(sum(1 for v in checks.values() if v) / max(len(checks), 1), 3)
    failed = [k for k, v in checks.items() if not v]
    return {
        "passed": passed,
        "score": score,
        "failed": failed,
        "checks": checks,
        "details": details,
    }


def _read_bounded_artifact(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= limit:
            raise ValueError("invalid sandbox artifact size or type")
        data = handle.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("sandbox artifact size changed during read")
    return data


def render_html_screenshot(html: str, out_png: Path, width: int = 960, height: int = 720, *,
                           timeout_s: float = 10.0, cancel_event=None) -> Optional[str]:
    """Capture one frame 1 s after load and write it to ``out_png``; ``None`` when unavailable.

    Delegates to :mod:`src.verifiers.browser_capture` (allow-listed Seatbelt profile, DevTools pipe,
    request interception, CSP, network canary). The first call per process also runs the canary.
    """
    if not (1 <= width <= 1600 and 1 <= height <= 1600 and timeout_s > 0):
        _LOG.warning("HTML screenshot skipped: viewport or timeout outside supported bounds")
        return None
    if len(html.encode("utf-8")) > 1024 * 1024:
        _LOG.warning("HTML screenshot skipped: input exceeds 1 MiB")
        return None
    if cancel_event is not None and cancel_event.is_set():
        return None
    result = browser_capture.capture_html(html, width=width, height=height, frame_times_ms=(1000,),
                                          timeout_s=min(timeout_s, 10.0), cancel_event=cancel_event)
    if not result.ok or not result.frames:
        # result.reason is host-owned; page-controlled console text in result.errors is never logged.
        _LOG.warning("HTML screenshot unavailable: %s", result.reason or "no frame")
        return None
    if cancel_event is not None and cancel_event.is_set():
        return None
    try:
        out_png.write_bytes(result.frames[0].png)
    except OSError as exc:
        _LOG.warning("HTML screenshot unavailable: could not write PNG (%s)", type(exc).__name__)
        return None
    return str(out_png)
