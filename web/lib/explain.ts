// Plain-language explanations shown next to results, written for someone with no finance background.
import { pctText, withDefaults, type LimitValues } from "./limits";

export const TIPS = {
  nav: "NAV (net asset value) is the portfolio size that every percentage is measured against. If you didn't enter one, it's the total of your long positions.",
  vol: "Volatility measures how much the portfolio's value tends to swing. 20% a year means a typical year ends within about 20% up or down of where it started. About two years in three land inside that range.",
  factorShare: "Factors are broad forces that move many stocks at once, like the whole market, company size or a sector. The rest is specific risk: news about one company.",
  beta: "Beta compares the portfolio with the S&P 500. A beta of 0.8 means that when the market moves 1%, this portfolio tends to move about 0.8% the same way.",
  var: "Value at Risk (VaR) is a bad-day yardstick. A 1-day 99% VaR of 2% means that on 99 days out of 100 the loss should be smaller than 2% of the portfolio. It doesn't say how bad the other day can get; CVaR covers that.",
  cvar: "CVaR (also called expected shortfall) is the average loss on those worst 1-in-100 days. It is always bigger than VaR.",
  method: "Parametric figures come from the model's formula for how stocks move together. Historical figures replay the real daily moves of recent years on today's holdings, weighting recent days more. A big gap means the past had more extreme days than the formula expects.",
  horizon: "The 10-day column stretches the same idea over two trading weeks.",
  stress: "A stress test asks what the portfolio would lose if a past crisis, or a made-up shock, happened tomorrow. These are rough estimates, not predictions.",
  stressKind: "Historical scenarios replay a real event. Hypothetical ones are 'what if' shocks, like the market falling 20%. 'Approx.' means the shock sizes are rough until they are measured from data.",
  hitHardest: "The holding that would lose the most money in that scenario.",
  gross: "Gross is the total size of every position, with shorts counted as positive. It's the amount you would need to trade to close everything.",
  weight: "The position's size as a share of NAV. A negative weight is a short: a bet that the price falls.",
  positionBeta: "How much this stock tends to move when the S&P 500 moves 1%.",
  positionVol: "How much this stock on its own swings in a typical year.",
  shareOfRisk: "How much of the portfolio's total swings comes from this line. The shares add up to 100%. A negative share means it offsets other risk, like a hedge.",
  exposure: "How strongly the portfolio leans into this factor. 1.0 moves one-for-one with it, 0 means no lean, and a negative number moves the opposite way.",
  factorVol: "How much the factor itself swings in a typical year.",
  groups: "Market is the pull of the whole stock market. Style covers size, value, momentum and quality. Industry is sector bets. Specific is company news that no factor explains.",
  pctAdv: "The position's size compared with how much of that stock trades on a normal day.",
  exitCost: "The estimated cost of selling the whole position, from the gap between buy and sell prices and from pushing the price as you sell, as a share of its value.",
  alerts: "These notes flag where the portfolio breaks or nears its limits. Red means over a limit and amber means close to one. The limits start at the models' defaults, and you can change them under Limit settings.",
  histogram: "Each bar counts how many past days the portfolio would have gained or lost that much. Red bars are days worse than VaR.",
  backtest: "This replays today's holdings over the past year. It is not your actual past return, because you may not have held these positions. The left axis is the total gain or loss since the start, in percent, and the bottom axis shows the months. Point at any day to see its date, the total change since the start and that day's change. Dollar figures assume today's portfolio value was invested at the start.",
} as const;

export const SECTION_INTRO = {
  positions: "Each holding, how much it moves with the market, and how much of the portfolio's total risk it carries.",
  factors: "The broad forces behind the portfolio's swings. A large factor share means your stocks tend to rise and fall together.",
  var: "How much you could lose on a bad day. The 1-day 99% parametric figure is the main yardstick.",
  stress: "What the portfolio might lose if a past crisis or a made-up shock hit tomorrow.",
  limits: "Where the portfolio breaks or nears its limits. Red means over a limit and amber means close to one. The limits start at the models' defaults, and you can change them under Limit settings.",
} as const;

/** Explanations that quote the limits a run used. */
export function limitTips(l?: LimitValues | null) {
  const x = withDefaults(l);
  const v = pctText(Number(x.var_limit));
  const p = pctText(Number(x.liq_participation));
  return {
    limit: `The ${v} limit is a house rule, not a law. The models start at 2%, and you can change it under Limit settings. Over 100% means the portfolio carries more day-to-day risk than that rule allows.`,
    liquidity: `Liquidity is how quickly you could sell without pushing the price down. The models assume you sell at most ${p} of a stock's normal daily trading volume each day.`,
    daysToExit: `How many trading days it takes to sell the whole position at ${p} of normal daily volume.`,
    liquidityIntro: `How fast you could sell everything without moving prices, trading at most ${p} of each stock's normal daily volume.`,
    participation: p,
    varLimit: v,
  };
}
