interface VueRef<T>{value:T}
interface VueApplication {component(name:string,component:unknown):VueApplication;use(plugin:unknown):VueApplication;mount(host:string|Element):unknown}
declare const Vue: {
 createApp(options:unknown):VueApplication;
 defineComponent(options:unknown):unknown;
 ref<T>(value:T):VueRef<T>;
 reactive<T extends object>(value:T):T;
 computed<T>(fn:()=>T):VueRef<T>;
 watch<T>(source:()=>T,callback:(value:T,old:T|undefined)=>void,options?:{deep?:boolean;immediate?:boolean}):()=>void;
 onMounted(fn:()=>void):void;
 onBeforeUnmount(fn:()=>void):void;
 nextTick(fn?:()=>void):Promise<void>;
};
interface Window {WEMOVE_API_BASE?:string;WemovePlugins?:unknown[];WemoveStateFactory?:<T extends object>(state:T)=>T;WemoveThreeFactory?:unknown}
interface Window { WEMOVE_RESOURCES?:Record<string,string> }

declare namespace WUI { function trackWorkspace(): unknown; }
