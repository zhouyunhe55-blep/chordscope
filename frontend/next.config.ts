import type { NextConfig } from 'next';
const config:NextConfig={allowedDevOrigins:["127.0.0.1","localhost"],experimental:{proxyClientMaxBodySize:"210mb",proxyTimeout:330000},async rewrites(){return [{source:'/api/:path*',destination:`${process.env.API_URL || 'http://127.0.0.1:18000'}/api/:path*`}];}};
export default config;
