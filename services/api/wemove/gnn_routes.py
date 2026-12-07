"""Authenticated local GNN bridge; no training or external provider calls."""
import asyncio
import os
from contextlib import suppress

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request


def create_router(auth, wrap):
    router = APIRouter(prefix='/api/v1/gnn', dependencies=[Depends(auth)])

    async def forward(request, action, body=None):
        port = int(os.getenv('GNN_PORT', '8091'))
        url = f'http://127.0.0.1:{port}/api/platform-gnn/{action}'
        budget = body.get('budget', 0) if isinstance(body, dict) else 0
        long_design = action == 'design' and isinstance(budget, (int, float)) and budget > 64
        timeout = 740 if action == 'compare' or long_design else 190
        if action == 'design' and body.get('arm') == 'stepwise-gravity-start':
            timeout = 740
        if action == 'design' and body.get('arm') in ('stepwise-single-long', 'stepwise-two-drop', 'stepwise-one-two', 'stepwise-one-three', 'stepwise-one-four-joint') and type(budget) is int:
            if 32 <= budget <= 2048:
                timeout = 150 + 6 * budget
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async def send():
                try:
                    response = await client.request('GET' if body is None else 'POST', url, json=body)
                    value = response.json()
                except httpx.ConnectError:
                    raise HTTPException(503, 'GNN服务未启动，请使用 scripts/start_local.py 启动完整平台')
                except httpx.TimeoutException:
                    raise HTTPException(504, 'GNN计算超时，请减小搜索预算后重试')
                if not response.is_success or 'error' in value:
                    raise HTTPException(400, value.get('error', 'GNN计算失败'))
                return value

            task = asyncio.create_task(send())
            try:
                while not task.done():
                    if await request.is_disconnected():
                        task.cancel()
                        raise HTTPException(499, 'GNN操作已取消')
                    await asyncio.wait({task}, timeout=.2)
                return await task
            finally:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    @router.get('/model')
    async def model(request: Request):
        return wrap(await forward(request, 'model'))

    async def payload(request):
        raw = await request.body()
        if len(raw) > 16384:
            raise HTTPException(413, 'GNN请求最大16KB')
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(422, 'GNN请求需要有效JSON')
        if not isinstance(data, dict):
            raise HTTPException(422, 'GNN请求需要JSON对象')
        return data

    @router.post('/design')
    async def design(request: Request):
        data = await payload(request)
        if 'kit' not in data:
            return wrap(await forward(request, 'design', data))
        from .gnn_kits import registered_kit, kit_inventory, save_round
        ref = data.pop('kit')
        kit = registered_kit(ref)
        if not str(data.get('arm', '')).startswith('stepwise-') or data.get('lengthMode') != 'auto':
            raise HTTPException(422, '套装设计请使用逐步GNN和自动块数模式')
        if any(key in data for key in ('inventory', 'supportStock', 'target', 'geometryFamily')):
            raise HTTPException(422, '套装库存和模型版本由已登记版本读取，不能另填库存、支撑、固定块数或模型版本')
        model = await forward(request, 'model')
        data['inventory'] = kit_inventory(kit, model.get('assetHashes', {}), model.get('catalogModelHashes', {}))
        if all(item['definition'].get('model_id', '').startswith('rendered/') for item in kit['data']['items']):
            if 'rendered' not in model.get('geometryFamilies', []):
                raise HTTPException(422, 'GNN服务尚未启用渲染版模型，请重启完整服务')
            data['geometryFamily'] = 'rendered'
            if data.get('arm') not in ('stepwise-gravity-start', 'stepwise-paired', 'stepwise-all-actions', 'stepwise-single-long', 'stepwise-two-drop', 'stepwise-one-two', 'stepwise-one-three', 'stepwise-one-four-joint'):
                raise HTTPException(422, '渲染版套装请使用逐步GNN搜索入口')
            if data['arm'] not in model.get('arms', []):
                raise HTTPException(422, 'GNN服务尚未启用此搜索模式，请重启完整服务')
        elif data.get('arm') in ('stepwise-gravity-start', 'stepwise-single-long', 'stepwise-two-drop', 'stepwise-one-two', 'stepwise-one-three', 'stepwise-one-four-joint'):
            raise HTTPException(422, '此 GNN 模型需要渲染版套装')
        result = await forward(request, 'design', data)
        return wrap(save_round(result, kit, ref['project_id']))

    @router.post('/compare')
    async def compare(request: Request):
        data = await payload(request)
        if set(data) != {'searchId'}:
            raise HTTPException(422, '请只提供搜索ID')
        return wrap(await forward(request, 'compare', data))

    @router.post('/scheme')
    async def scheme(request: Request):
        data = await payload(request)
        if set(data) != {'searchId', 'candidateId'}:
            raise HTTPException(422, '请提供搜索ID和候选ID')
        from .gnn_kits import round_context, bind_scheme
        context = round_context(data['searchId'])
        if context and data['candidateId'] not in context['candidate_ids']:
            raise HTTPException(422, '候选不属于该套装搜索')
        value = await forward(request, 'scheme', data)
        return wrap(bind_scheme(value, context, data['candidateId']) if context else value)

    return router

