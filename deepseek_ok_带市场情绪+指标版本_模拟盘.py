import os
import time
import schedule
from datetime import datetime, timedelta
import json
import re
from typing import Optional, Dict, Any

import ccxt
import pandas as pd
import requests
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

# 初始化DeepSeek客户端
deepseek_client = OpenAI(
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com"
)

# 初始化OKX交易所（仅用于行情数据）
exchange = ccxt.okx({
    'options': {
        'defaultType': 'swap',
    },
    'apiKey': os.getenv('OKX_API_KEY'),
    'secret': os.getenv('OKX_SECRET'),
    'password': os.getenv('OKX_PASSWORD'),
})

# 交易参数配置
TRADE_CONFIG = {
    'symbol': 'BTC/USDT:USDT',
    'leverage': 10,
    'timeframe': '15m',
    'test_mode': True,  # 模拟盘默认开启
    'data_points': 96,
    'analysis_periods': {
        'short_term': 20,
        'medium_term': 50,
        'long_term': 96
    },
    'position_management': {
        'enable_intelligent_position': True,
        'base_usdt_amount': 100,
        'high_confidence_multiplier': 1.5,
        'medium_confidence_multiplier': 1.0,
        'low_confidence_multiplier': 0.5,
        'max_position_ratio': 10,
        'trend_strength_multiplier': 1.2
    }
}

# 全局变量
price_history = []
signal_history = []


class PaperTrader:
    """简单的模拟盘执行器，复用智能仓位逻辑。"""

    def __init__(self, initial_balance: float = 1000.0, contract_size: float = 0.01, leverage: int = 10):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.contract_size = contract_size
        self.leverage = leverage
        self.position: Optional[Dict[str, Any]] = None
        self.trade_history = []

    def _record_trade(self, action: str, side: Optional[str], contracts: float, price: float, pnl: float = 0.0,
                      note: str = ""):
        self.trade_history.append({
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'action': action,
            'side': side,
            'contracts': round(contracts, 4),
            'price': round(price, 2),
            'pnl': round(pnl, 4),
            'balance': round(self.balance, 2),
            'note': note,
        })

    def has_position(self) -> bool:
        return bool(self.position and self.position.get('contracts', 0) > 0)

    def get_position_summary(self, price: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not self.has_position():
            return None

        summary = self.position.copy()
        if price is not None:
            summary['unrealized_pnl'] = round(self.calculate_unrealized(price), 4)
        return summary

    def calculate_unrealized(self, price: float) -> float:
        if not self.has_position():
            return 0.0

        side = self.position['side']
        entry_price = self.position['entry_price']
        contracts = self.position['contracts']
        price_diff = price - entry_price if side == 'long' else entry_price - price
        return price_diff * contracts * self.contract_size

    def open_position(self, side: str, contracts: float, price: float):
        self.position = {
            'side': side,
            'contracts': round(contracts, 4),
            'entry_price': price,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        self._record_trade('open', side, contracts, price, note='开仓')

    def close_position(self, price: float) -> float:
        if not self.has_position():
            return 0.0

        side = self.position['side']
        contracts = self.position['contracts']
        entry_price = self.position['entry_price']
        price_diff = price - entry_price if side == 'long' else entry_price - price
        pnl = price_diff * contracts * self.contract_size
        self.balance += pnl
        self._record_trade('close', side, contracts, price, pnl=pnl, note='平仓')
        self.position = None
        return pnl

    def adjust_position(self, side: str, target_contracts: float, price: float):
        if target_contracts <= 0:
            closed_pnl = self.close_position(price)
            if closed_pnl:
                print(f"🏁 仓位清零，模拟盈亏: {closed_pnl:.2f} USDT")
            return

        if not self.has_position():
            self.open_position(side, target_contracts, price)
            return

        current_side = self.position['side']
        current_contracts = self.position['contracts']
        entry_price = self.position['entry_price']

        if side != current_side:
            pnl = self.close_position(price)
            if pnl:
                print(f"🔁 反向开仓，先平仓盈亏: {pnl:.2f} USDT")
            self.open_position(side, target_contracts, price)
            return

        if abs(target_contracts - current_contracts) < 1e-4:
            return

        if target_contracts > current_contracts:
            add_contracts = target_contracts - current_contracts
            new_entry = (
                entry_price * current_contracts + price * add_contracts
            ) / target_contracts
            self.position['contracts'] = round(target_contracts, 4)
            self.position['entry_price'] = new_entry
            self._record_trade('add', side, add_contracts, price, note='加仓')
        else:
            reduce_contracts = current_contracts - target_contracts
            price_diff = price - entry_price if side == 'long' else entry_price - price
            pnl = price_diff * reduce_contracts * self.contract_size
            self.balance += pnl
            self.position['contracts'] = round(target_contracts, 4)
            self._record_trade('reduce', side, reduce_contracts, price, pnl=pnl, note='减仓')

            if self.position['contracts'] <= TRADE_CONFIG.get('min_amount', 0.0):
                self.close_position(price)

    def equity(self, price: Optional[float] = None) -> float:
        unrealized = self.calculate_unrealized(price) if price is not None else 0.0
        return self.balance + unrealized

    def print_summary(self, price: Optional[float] = None):
        equity = self.equity(price)
        print("📘 模拟账户状态")
        print(f"   - 初始资金: {self.initial_balance:.2f} USDT")
        print(f"   - 当前余额: {self.balance:.2f} USDT")
        if self.has_position():
            pos = self.get_position_summary(price)
            print(f"   - 持仓方向: {pos['side']} | 仓位: {pos['contracts']:.4f} 张 | 入场价: {pos['entry_price']:.2f}")
            if price is not None:
                print(f"   - 未实现盈亏: {pos['unrealized_pnl']:.2f} USDT")
        else:
            print("   - 当前空仓")
        if price is not None:
            print(f"   - 总权益(含未实现盈亏): {equity:.2f} USDT")
        print("-")


def initialize_market_metadata() -> bool:
    """加载合约规格信息供模拟盘使用。"""
    try:
        print("🔍 获取合约规格...")
        markets = exchange.load_markets()
        market = markets[TRADE_CONFIG['symbol']]
        TRADE_CONFIG['contract_size'] = float(market.get('contractSize', 0.01))
        TRADE_CONFIG['min_amount'] = market['limits']['amount']['min']
        print(f"✅ 合约乘数: {TRADE_CONFIG['contract_size']}")
        print(f"✅ 最小下单量: {TRADE_CONFIG['min_amount']}")
        return True
    except Exception as exc:
        print(f"⚠️ 获取合约规格失败: {exc}")
        TRADE_CONFIG.setdefault('contract_size', 0.01)
        TRADE_CONFIG.setdefault('min_amount', 0.01)
        return False


def calculate_paper_intelligent_position(trader: PaperTrader, signal_data: Dict[str, Any],
                                          price_data: Dict[str, Any]) -> float:
    """基于模拟账户余额的智能仓位计算。"""
    config = TRADE_CONFIG['position_management']

    if not config.get('enable_intelligent_position', True):
        fixed_contracts = max(TRADE_CONFIG.get('min_amount', 0.01), 0.1)
        print(f"🔧 智能仓位关闭，使用固定仓位: {fixed_contracts} 张")
        return fixed_contracts

    try:
        usdt_balance = trader.balance
        base_usdt = config['base_usdt_amount']
        print(f"💰 模拟余额: {usdt_balance:.2f} USDT，基准下单额: {base_usdt}")

        confidence_multiplier = {
            'HIGH': config['high_confidence_multiplier'],
            'MEDIUM': config['medium_confidence_multiplier'],
            'LOW': config['low_confidence_multiplier'],
        }.get(signal_data.get('confidence', 'MEDIUM'), 1.0)

        trend = price_data.get('trend_analysis', {}).get('overall', '震荡整理')
        trend_multiplier = config['trend_strength_multiplier'] if trend in ['强势上涨', '强势下跌'] else 1.0

        rsi = price_data.get('technical_data', {}).get('rsi', 50)
        rsi_multiplier = 0.7 if (rsi > 75 or rsi < 25) else 1.0

        suggested_usdt = base_usdt * confidence_multiplier * trend_multiplier * rsi_multiplier
        max_usdt = usdt_balance * config['max_position_ratio']
        final_usdt = min(suggested_usdt, max_usdt)

        contract_size = final_usdt / (price_data['price'] * TRADE_CONFIG['contract_size'])
        contract_size = round(max(contract_size, TRADE_CONFIG.get('min_amount', 0.01)), 2)

        print("📊 仓位计算明细:")
        print(f"   - 信心倍数: {confidence_multiplier}")
        print(f"   - 趋势倍数: {trend_multiplier}")
        print(f"   - RSI倍数: {rsi_multiplier}")
        print(f"   - 建议投入: {suggested_usdt:.2f} USDT")
        print(f"   - 最终投入: {final_usdt:.2f} USDT")
        print(f"   - 目标仓位: {contract_size:.2f} 张")

        return contract_size
    except Exception as exc:
        print(f"❌ 仓位计算失败，原因: {exc}")
        fallback_usdt = config['base_usdt_amount']
        fallback_contracts = fallback_usdt / (price_data['price'] * TRADE_CONFIG.get('contract_size', 0.01))
        return round(max(fallback_contracts, TRADE_CONFIG.get('min_amount', 0.01)), 2)


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df['sma_5'] = df['close'].rolling(window=5, min_periods=1).mean()
        df['sma_20'] = df['close'].rolling(window=20, min_periods=1).mean()
        df['sma_50'] = df['close'].rolling(window=50, min_periods=1).mean()

        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']

        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))

        df['bb_middle'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']

        df['resistance'] = df['high'].rolling(20).max()
        df['support'] = df['low'].rolling(20).min()

        return df.bfill().ffill()
    except Exception as exc:
        print(f"技术指标计算失败: {exc}")
        return df


def get_support_resistance_levels(df: pd.DataFrame, lookback: int = 20) -> Dict[str, float]:
    try:
        recent_high = df['high'].tail(lookback).max()
        recent_low = df['low'].tail(lookback).min()
        current_price = df['close'].iloc[-1]

        bb_upper = df['bb_upper'].iloc[-1]
        bb_lower = df['bb_lower'].iloc[-1]

        return {
            'static_resistance': recent_high,
            'static_support': recent_low,
            'dynamic_resistance': bb_upper,
            'dynamic_support': bb_lower,
            'price_vs_resistance': ((recent_high - current_price) / current_price) * 100,
            'price_vs_support': ((current_price - recent_low) / recent_low) * 100,
        }
    except Exception as exc:
        print(f"支撑阻力计算失败: {exc}")
        return {}


def get_sentiment_indicators() -> Optional[Dict[str, Any]]:
    try:
        API_URL = "https://service.cryptoracle.network/openapi/v2/endpoint"
        API_KEY = "7ad48a56-8730-4238-a714-eebc30834e3e"

        end_time = datetime.now()
        start_time = end_time - timedelta(hours=4)

        request_body = {
            "apiKey": API_KEY,
            "endpoints": ["CO-A-02-01", "CO-A-02-02"],
            "startTime": start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "endTime": end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "timeType": "15m",
            "token": ["BTC"]
        }

        headers = {"Content-Type": "application/json", "X-API-KEY": API_KEY}
        response = requests.post(API_URL, json=request_body, headers=headers, timeout=10)

        if response.status_code != 200:
            return None

        data = response.json()
        if data.get("code") != 200 or not data.get("data"):
            return None

        time_periods = data["data"][0]["timePeriods"]
        for period in time_periods:
            sentiment = {}
            valid = False
            for item in period.get("data", []):
                endpoint = item.get("endpoint")
                value = item.get("value", "").strip()
                if value and endpoint in ["CO-A-02-01", "CO-A-02-02"]:
                    try:
                        sentiment[endpoint] = float(value)
                        valid = True
                    except (ValueError, TypeError):
                        continue

            if valid and "CO-A-02-01" in sentiment and "CO-A-02-02" in sentiment:
                positive = sentiment['CO-A-02-01']
                negative = sentiment['CO-A-02-02']
                net_sentiment = positive - negative
                data_delay = int((datetime.now() - datetime.strptime(period['startTime'], '%Y-%m-%d %H:%M:%S')).total_seconds() // 60)
                print(f"✅ 使用情绪时间段: {period['startTime']} (延迟 {data_delay} 分钟)")
                return {
                    'positive_ratio': positive,
                    'negative_ratio': negative,
                    'net_sentiment': net_sentiment,
                    'data_time': period['startTime'],
                    'data_delay_minutes': data_delay,
                }
        return None
    except Exception as exc:
        print(f"情绪指标获取失败: {exc}")
        return None


def get_market_trend(df: pd.DataFrame) -> Dict[str, Any]:
    try:
        current_price = df['close'].iloc[-1]
        trend_short = "上涨" if current_price > df['sma_20'].iloc[-1] else "下跌"
        trend_medium = "上涨" if current_price > df['sma_50'].iloc[-1] else "下跌"
        macd_trend = "bullish" if df['macd'].iloc[-1] > df['macd_signal'].iloc[-1] else "bearish"

        if trend_short == "上涨" and trend_medium == "上涨":
            overall_trend = "强势上涨"
        elif trend_short == "下跌" and trend_medium == "下跌":
            overall_trend = "强势下跌"
        else:
            overall_trend = "震荡整理"

        return {
            'short_term': trend_short,
            'medium_term': trend_medium,
            'macd': macd_trend,
            'overall': overall_trend,
            'rsi_level': df['rsi'].iloc[-1],
        }
    except Exception as exc:
        print(f"趋势分析失败: {exc}")
        return {}


def get_btc_ohlcv_enhanced() -> Optional[Dict[str, Any]]:
    try:
        ohlcv = exchange.fetch_ohlcv(
            TRADE_CONFIG['symbol'],
            TRADE_CONFIG['timeframe'],
            limit=TRADE_CONFIG['data_points']
        )
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

        df = calculate_technical_indicators(df)
        current_data = df.iloc[-1]
        previous_data = df.iloc[-2]

        trend_analysis = get_market_trend(df)
        levels_analysis = get_support_resistance_levels(df)

        return {
            'price': current_data['close'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'high': current_data['high'],
            'low': current_data['low'],
            'volume': current_data['volume'],
            'timeframe': TRADE_CONFIG['timeframe'],
            'price_change': ((current_data['close'] - previous_data['close']) / previous_data['close']) * 100,
            'kline_data': df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].tail(10).to_dict('records'),
            'technical_data': {
                'sma_5': current_data.get('sma_5', 0),
                'sma_20': current_data.get('sma_20', 0),
                'sma_50': current_data.get('sma_50', 0),
                'rsi': current_data.get('rsi', 0),
                'macd': current_data.get('macd', 0),
                'macd_signal': current_data.get('macd_signal', 0),
                'macd_histogram': current_data.get('macd_histogram', 0),
                'bb_upper': current_data.get('bb_upper', 0),
                'bb_lower': current_data.get('bb_lower', 0),
                'bb_position': current_data.get('bb_position', 0),
                'volume_ratio': current_data.get('volume_ratio', 0),
            },
            'trend_analysis': trend_analysis,
            'levels_analysis': levels_analysis,
            'full_data': df,
        }
    except Exception as exc:
        print(f"获取行情失败: {exc}")
        return None


def generate_technical_analysis_text(price_data: Dict[str, Any]) -> str:
    if 'technical_data' not in price_data:
        return "技术指标数据不可用"

    tech = price_data['technical_data']
    trend = price_data.get('trend_analysis', {})
    levels = price_data.get('levels_analysis', {})

    def safe_float(value, default=0.0):
        return float(value) if value and pd.notna(value) else default

    analysis_text = f"""
    【技术指标分析】
    📈 移动平均线:
    - 5周期: {safe_float(tech['sma_5']):.2f}
    - 20周期: {safe_float(tech['sma_20']):.2f}
    - 50周期: {safe_float(tech['sma_50']):.2f}

    🎯 趋势分析:
    - 短期趋势: {trend.get('short_term', 'N/A')}
    - 中期趋势: {trend.get('medium_term', 'N/A')}
    - 整体趋势: {trend.get('overall', 'N/A')}
    - MACD方向: {trend.get('macd', 'N/A')}

    📊 动量指标:
    - RSI: {safe_float(tech['rsi']):.2f}
    - MACD: {safe_float(tech['macd']):.4f}
    - 信号线: {safe_float(tech['macd_signal']):.4f}

    🎚️ 布林带位置: {safe_float(tech['bb_position']):.2%}

    💰 关键水平:
    - 静态阻力: {safe_float(levels.get('static_resistance', 0.0)):.2f}
    - 静态支撑: {safe_float(levels.get('static_support', 0.0)):.2f}
    """
    return analysis_text


def safe_json_parse(json_str: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        try:
            json_str = json_str.replace("'", '"')
            json_str = re.sub(r'(\w+):', r'"\1":', json_str)
            json_str = re.sub(r',\s*}', '}', json_str)
            json_str = re.sub(r',\s*]', ']', json_str)
            return json.loads(json_str)
        except json.JSONDecodeError as exc:
            print(f"JSON解析失败: {exc}, 内容: {json_str}")
            return None


def create_fallback_signal(price_data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "signal": "HOLD",
        "reason": "DeepSeek信号不可用，保持观望",
        "stop_loss": price_data['price'] * 0.98,
        "take_profit": price_data['price'] * 1.02,
        "confidence": "LOW",
        "is_fallback": True,
    }


def analyze_with_deepseek(price_data: Dict[str, Any], trader: PaperTrader) -> Dict[str, Any]:
    technical_analysis = generate_technical_analysis_text(price_data)
    kline_text = f"【最近5根{TRADE_CONFIG['timeframe']}K线】\n"
    for i, kline in enumerate(price_data['kline_data'][-5:]):
        trend = "阳线" if kline['close'] > kline['open'] else "阴线"
        change = ((kline['close'] - kline['open']) / kline['open']) * 100
        kline_text += f"K线{i + 1}: {trend} 开:{kline['open']:.2f} 收:{kline['close']:.2f} 涨跌:{change:+.2f}%\n"

    sentiment_data = get_sentiment_indicators()
    if sentiment_data:
        sign = '+' if sentiment_data['net_sentiment'] >= 0 else ''
        sentiment_text = (
            f"【市场情绪】乐观 {sentiment_data['positive_ratio']:.1%} / "
            f"悲观 {sentiment_data['negative_ratio']:.1%} 净值 {sign}{sentiment_data['net_sentiment']:.3f}"
        )
    else:
        sentiment_text = "【市场情绪】暂不可用"

    current_pos = trader.get_position_summary(price_data['price'])
    if current_pos:
        position_text = (
            f"{current_pos['side']}仓, 数量:{current_pos['contracts']:.4f}, "
            f"浮盈亏:{current_pos.get('unrealized_pnl', 0.0):+.2f} USDT"
        )
    else:
        position_text = "无持仓"

    signal_text = ""
    if signal_history:
        last_signal = signal_history[-1]
        signal_text = f"【上次信号】{last_signal.get('signal', 'N/A')} | 信心: {last_signal.get('confidence', 'N/A')}"

    prompt = f"""
    你是一名严格执行交易规则的加密货币分析师，请基于以下信息给出BTC永续合约的下一步操作建议。

    {kline_text}

    {technical_analysis}

    {signal_text}

    {sentiment_text}

    【当前行情】
    - 价格: ${price_data['price']:,.2f}
    - 时间: {price_data['timestamp']}
    - 当根最高: ${price_data['high']:,.2f}
    - 当根最低: ${price_data['low']:,.2f}
    - 成交量: {price_data['volume']:.2f} BTC
    - 价格变化: {price_data['price_change']:+.2f}%
    - 当前持仓: {position_text}

    【交易原则】
    1. 技术指标(趋势、动量、支撑阻力)占主要权重。
    2. 市场情绪只作辅助验证，不得单独作为理由。
    3. 需要明确给出 BUY / SELL / HOLD 之一。
    4. 若建议反向操作，请给出充分理由。

    请严格用JSON格式回复：
    {{
        "signal": "BUY|SELL|HOLD",
        "reason": "简要分析理由",
        "stop_loss": 数值,
        "take_profit": 数值,
        "confidence": "HIGH|MEDIUM|LOW"
    }}
    """

    try:
        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一位严格执行风控的专业量化交易员。"},
                {"role": "user", "content": prompt},
            ],
            stream=False,
            temperature=0.1,
        )

        result = response.choices[0].message.content
        print(f"DeepSeek原始回复: {result}")

        start_idx = result.find('{')
        end_idx = result.rfind('}') + 1

        if start_idx != -1 and end_idx > start_idx:
            json_str = result[start_idx:end_idx]
            signal_data = safe_json_parse(json_str) or create_fallback_signal(price_data)
        else:
            signal_data = create_fallback_signal(price_data)

        required_fields = ['signal', 'reason', 'stop_loss', 'take_profit', 'confidence']
        if not all(field in signal_data for field in required_fields):
            signal_data = create_fallback_signal(price_data)

        signal_data['timestamp'] = price_data['timestamp']
        signal_history.append(signal_data)
        if len(signal_history) > 30:
            signal_history.pop(0)

        return signal_data
    except Exception as exc:
        print(f"DeepSeek分析失败: {exc}")
        return create_fallback_signal(price_data)


def execute_paper_trade(signal_data: Dict[str, Any], price_data: Dict[str, Any], trader: PaperTrader):
    current_price = price_data['price']
    print("📢 模拟交易信号")
    print(f"   - 信号: {signal_data['signal']}")
    print(f"   - 信心: {signal_data['confidence']}")
    print(f"   - 理由: {signal_data['reason']}")
    print(f"   - 止损: {signal_data['stop_loss']:.2f}")
    print(f"   - 止盈: {signal_data['take_profit']:.2f}")

    if signal_data['signal'] == 'HOLD':
        print("🕒 信号为HOLD，保持现有仓位")
        return

    target_contracts = calculate_paper_intelligent_position(trader, signal_data, price_data)
    side = 'long' if signal_data['signal'] == 'BUY' else 'short'
    trader.adjust_position(side, target_contracts, current_price)


def run_strategy_cycle(trader: PaperTrader):
    price_data = get_btc_ohlcv_enhanced()
    if not price_data:
        return

    signal = analyze_with_deepseek(price_data, trader)
    execute_paper_trade(signal, price_data, trader)

    price_history.append(price_data)
    if len(price_history) > 96:
        price_history.pop(0)

    trader.print_summary(price_data['price'])


def start_paper_trading(trader: PaperTrader, interval_minutes: int = 15):
    print("🚀 启动DeepSeek情绪指标模拟盘策略")
    if 'contract_size' not in TRADE_CONFIG or TRADE_CONFIG.get('contract_size', 0) <= 0:
        initialize_market_metadata()
    trader.contract_size = TRADE_CONFIG.get('contract_size', trader.contract_size)

    run_strategy_cycle(trader)
    schedule.every(interval_minutes).minutes.do(run_strategy_cycle, trader)

    try:
        while True:
            schedule.run_pending()
            time.sleep(1)
    except KeyboardInterrupt:
        print("🛑 手动停止模拟盘")
        trader.print_summary()
        print("最近交易记录:")
        for trade in trader.trade_history[-10:]:
            print(trade)


if __name__ == "__main__":
    initialize_market_metadata()
    paper_trader = PaperTrader(
        initial_balance=1000.0,
        contract_size=TRADE_CONFIG.get('contract_size', 0.01),
        leverage=TRADE_CONFIG['leverage']
    )
    start_paper_trading(paper_trader)
