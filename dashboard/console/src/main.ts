import { mount } from 'svelte';
import './design/tokens.css';
import './design/fonts.css';
import './design/base.css';
import App from './App.svelte';

const target = document.getElementById('app');
if (!target) throw new Error('index.html has no #app');
mount(App, { target });
