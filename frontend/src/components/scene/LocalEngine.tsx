/**
 * Local steering driver (render-loop, priority -3).
 *
 * Three engines, one pose truth (simRef.sim + store telemetry):
 *  - worker: MaleCNS rate connectome in a Web Worker. Main thread
 *    senses the world (world.ts port), sends channels, the worker
 *    integrates 4 rate steps + decoder, main thread steps the body
 *    with the returned commands. 18 Hz ticks, one in flight.
 *  - reflex: reflex/MLP/hybrid fallback (engine.ts stepSim) — the
 *    fly moves on open before the worker pack loads, and whenever
 *    the worker is unavailable. Labelled REFLEX FALLBACK in the UI.
 *  - backend: this component stands down; backend ticks drive.
 */
import { useEffect, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import {
  companionPoseRef, localDriverFlags, movingDotRef, simRef,
  trainingRef, useSimStore, type TickPayload, type Vec3,
} from '../../store/useSimStore'
import {
  COMPANION_TICK_EVERY, CompanionGuard, mergeSocialChannels,
  socialStimulus,
} from '../../sim/social'
import {
  createSim, stepSim, swoopThreat,
  type Env, type FlightState, type LocalControlMode, type Motor,
} from '../../sim/engine'
import {
  onWorkerTick, resolveNeuronIds, sendWorkerTick, workerLiveRef,
  type TickResult,
} from '../../sim/connectome/client'
import { TICK_DT, type Commands } from '../../sim/connectome/rateSim'
import {
  ChallengeRun, channelsFromSensory, createWorld, senseWorld,
  stepBody, type WorldSensory, type WorldState,
} from '../../sim/connectome/world'
import { evolveAsync, evolutionInFlight } from '../../sim/evolutionClient'

const EPISODE_SECONDS = 26

interface PendingTick {
  sensory: WorldSensory
  channels: Record<string, number>
  dt: number
  companionSensory: WorldSensory | null
  companionDt: number
  socialDistanceM: number | null
  socialSide: number
}

export default function LocalEngine() {
  const acc = useRef(0)
  const tick = useRef(0)
  const seq = useRef(0)
  const worldRef = useRef<WorldState | null>(null)
  const pendingRef = useRef<PendingTick | null>(null)
  const challengeRef = useRef<{
    run: ChallengeRun; runId: number; elapsed: number
    lastPublishMs: number
  } | null>(null)
  const silencedCache = useRef<{ key: string; ids: string[] }>({
    key: '', ids: [],
  })
  const companionWorldRef = useRef<WorldState | null>(null)
  const companionGuardRef = useRef(new CompanionGuard())
  const lastCompanionPublishMs = useRef(0)

  useEffect(() => {
    onWorkerTick((result: TickResult) => {
      const s = useSimStore.getState()
      const pending = pendingRef.current
      const world = worldRef.current
      pendingRef.current = null
      if (!pending || !world || s.engineSource !== 'worker') return
      const stateLabel = stepBody(
        world, result.commands, pending.sensory, pending.dt)
      const state = (stateLabel === 'FEEDING'
        ? 'LANDED' : stateLabel) as FlightState

      // Second fly: step its body with its own connectome commands
      // (same worker graph, half tick rate). Guard sheds it if
      // worker ticks stay over budget -- labelled in the HUD.
      const companionWorld = companionWorldRef.current
      if (result.companion && companionWorld && pending.companionSensory) {
        const cLabel = stepBody(
          companionWorld, result.companion.commands,
          pending.companionSensory, pending.companionDt)
        companionPoseRef.pos = [...companionWorld.pos] as Vec3
        companionPoseRef.vel = [...companionWorld.vel] as Vec3
        companionPoseRef.heading = companionWorld.heading
        companionPoseRef.pitch = companionWorld.pitch
        companionPoseRef.roll = companionWorld.roll
        companionPoseRef.wingSpeed = companionWorld.wingSpeed
        companionPoseRef.landed = companionWorld.landed
        companionPoseRef.escape = result.companion.commands.escape
        companionPoseRef.proboscisExtend =
          result.companion.commands.proboscis_extend
        companionPoseRef.state = cLabel
        companionPoseRef.distanceM = pending.socialDistanceM
        companionPoseRef.side = pending.socialSide
        const nowMs = performance.now()
        if (nowMs - lastCompanionPublishMs.current > 250) {
          lastCompanionPublishMs.current = nowMs
          s.setCompanion({
            state: cLabel,
            distanceM: pending.socialDistanceM,
            side: pending.socialSide,
            turn: result.companion.commands.turn,
            turnConnectomeShare:
              result.companion.components.turn?.connectome_share ?? null,
            escape: result.companion.commands.escape,
            tickMs: result.companion.tickMs,
          })
        }
        if (!companionGuardRef.current.observe(result.tickMs) &&
            !s.socialShed) {
          s.setSocialShed(true)
          s.logEvent('companion fly shed — worker tick over ' +
            'budget (performance guard); toggle SOCIAL to retry')
        }
      }

      // Client challenge scoring (shared with the bench worker).
      const ch = challengeRef.current
      if (ch && s.clientChallenge?.phase === 'running') {
        ch.elapsed += pending.dt
        const outcome = ch.run.postTick(
          ch.elapsed, result.commands, pending.sensory)
        const now = performance.now()
        if (outcome || now - ch.lastPublishMs > 250) {
          ch.lastPublishMs = now
          s.setClientChallenge({
            ...s.clientChallenge,
            phase: outcome
              ? (outcome.success ? 'success' : 'failed') : 'running',
            elapsedS: ch.elapsed,
            timeoutS: ch.run.timeoutS,
            metrics: { ...ch.run.metrics },
            reason: outcome?.reason ?? '',
          })
          if (outcome) {
            s.logEvent(
              `challenge ${outcome.success ? 'SUCCESS' : 'failed'}: ` +
              outcome.reason)
          }
        }
      }

      // Mirror into the shared pose/sensory truth.
      const st = simRef.sim
      st.pos = [...world.pos] as Vec3
      st.vel = [...world.vel] as Vec3
      st.heading = world.heading
      st.pitch = world.pitch
      st.roll = world.roll
      st.wing_speed = world.wingSpeed
      st.state = state
      st.landed = world.landed
      st.time = world.time
      st.sensory = pending.sensory
      const cmd: Commands = result.commands
      const motor: Motor = {
        left_turn: cmd.left_turn, right_turn: cmd.right_turn,
        thrust: cmd.thrust, escape: cmd.escape,
        climb: cmd.climb, dive: cmd.dive, pitch: cmd.pitch,
      }
      st.motor = motor
      movingDotRef.pos = world.movingDot
        ? [...world.movingDot] as Vec3 : null
      if ((result.shuffle?.seed ?? null) !==
          (s.shuffleReport?.seed ?? null)) {
        s.setShuffleReport(result.shuffle)
      }

      tick.current += 1
      const sen = pending.sensory
      const prompt =
        state === 'EVADING'
          ? `Looming threat closing (${sen.looming.toFixed(2)})`
          : state === 'FORAGING'
            ? `Odor L ${sen.odor_left.toFixed(2)} / R ` +
              `${sen.odor_right.toFixed(2)} — connectome steering`
            : state === 'LANDED' ? 'On food source, feeding'
            : 'Meadow nominal; connectome cruising'
      const flatComponents: Record<string, number> = {}
      for (const [comp, fields] of Object.entries(result.components)) {
        for (const [k, v] of Object.entries(fields)) {
          if (typeof v === 'number') flatComponents[`${comp}_${k}`] = v
        }
      }
      const payload: TickPayload = {
        tick: tick.current,
        fly: {
          pos: [...world.pos] as Vec3, vel: [...world.vel] as Vec3,
          rot: [world.pitch, world.heading, world.roll],
          wing_speed: world.wingSpeed,
        },
        sensory: sen, motor, state,
        llm: {
          status: 'offline',
          prompt_summary: prompt,
          sensory_injection: {
            vision_left: +sen.vision_left.toFixed(2),
            vision_center: +sen.vision_center.toFixed(2),
            vision_right: +sen.vision_right.toFixed(2),
            looming: +sen.looming.toFixed(2),
            odor_left: +sen.odor_left.toFixed(2),
            odor_right: +sen.odor_right.toFixed(2),
          },
          interpreted_intent: '', active_neurons: [], reasoning: '',
          latency_ms: 0, provenance: 'none',
        },
        mode: 'connectome_rate',
        pathways: result.pathways,
        proboscisExtend: cmd.proboscis_extend,
        pureConnectome: s.pureConnectome,
        gfCut: s.gfCut,
        commandComponents: flatComponents,
        decoderCalibration: {
          excitatory_gain: 1.0, inhibitory_gain: 0.6,
          worker_tick_ms: +result.tickMs.toFixed(2),
          injected_neurons: result.injected,
        },
        causality: {
          tick: tick.current, state, mode: 'connectome_rate',
          brain_source: 'malecns (browser worker)',
          gf_cut: s.gfCut,
          sensors: {
            vision_left: sen.vision_left,
            vision_center: sen.vision_center,
            vision_right: sen.vision_right, looming: sen.looming,
            odor_left: sen.odor_left, odor_right: sen.odor_right,
            taste_sweet: sen.taste_sweet ?? 0,
            taste_bitter: sen.taste_bitter ?? 0,
            feeding: sen.feeding ?? 0,
          },
          channels_injected: pending.channels,
          pools: result.pools,
          taste_pool: {
            mean: result.pools['gustatory']?.mean ?? null,
            count: result.pools['gustatory']?.count ?? 0,
            label: 'gustatory pool (taste intensity; no ' +
              'sweet/bitter valence in annotations)',
            route: 'taste intensity -> gustatory pool -> graph; ' +
              'valence via labelled interface terms only',
          },
          components: result.components,
          commands_raw: result.commandsRaw,
          commands: result.commands,
          honesty: 'browser worker: MaleCNS extract (7,998 of ' +
            '~165k neurons) + Python decoder port; interface term ' +
            'labelled, pure mode zeroes it',
        },
        world: {
          obstacles: world.obstacles, foods: world.foods,
          threat: world.threat && world.time < world.threatUntil
            ? world.threat : null,
          movingDot: world.movingDot,
          light_on: world.lightOn,
          counts: {
            foods: world.foods.length,
            obstacles: world.obstacles.length,
          },
        },
      }
      s.setTelemetry(payload, 'local')
    })
    return () => onWorkerTick(null)
  }, [])

  useFrame((_, rawDt) => {
    const s = useSimStore.getState()
    if (s.paused || s.engineSource === 'backend') return
    if (s.engineSource === 'worker') {
      workerFrame(s, rawDt)
    } else {
      reflexFrame(s, rawDt)
    }
  }, -3)

  function workerFrame(
    s: ReturnType<typeof useSimStore.getState>, rawDt: number,
  ): void {
    // Challenge lifecycle: adopt the seeded challenge world.
    const cc = s.clientChallenge
    if (cc?.phase === 'running' &&
        challengeRef.current?.runId !== cc.runId) {
      const run = new ChallengeRun(cc.id, cc.seed, s.obstacles)
      challengeRef.current = {
        run, runId: cc.runId, elapsed: 0, lastPublishMs: 0,
      }
      worldRef.current = run.world
      localDriverFlags.resetWorld = false
      s.setClientChallenge({
        ...cc, timeoutS: run.timeoutS, elapsedS: 0, metrics: null,
      })
      s.logEvent(`challenge stimulus: ${run.setup.objective}`)
    }
    if (!cc && challengeRef.current) {
      challengeRef.current = null
      if (worldRef.current) worldRef.current.movingDot = null
      movingDotRef.pos = null
    }
    const challengeActive =
      !!challengeRef.current && cc?.phase === 'running'

    if (!worldRef.current || localDriverFlags.resetWorld) {
      const st = simRef.sim
      const world = createWorld(
        s.obstacles, s.foods, [...st.pos] as Vec3, st.heading)
      world.pitch = st.pitch; world.roll = st.roll
      world.lightOn = s.lightOn
      if (s.threatActive && s.threatPos) {
        world.threat = s.threatPos
        world.threatUntil = 3.2
      }
      worldRef.current = world
      localDriverFlags.resetWorld = false
      challengeRef.current = null
    }
    const world = worldRef.current
    world.lightOn = s.lightOn
    if (!challengeActive) {
      world.obstacles = s.obstacles
      world.foods = s.foods
      if (s.threatActive && s.threatPos) {
        const cur = world.threat
        const moved = !cur ||
          Math.hypot(cur[0] - s.threatPos[0],
            cur[1] - s.threatPos[1], cur[2] - s.threatPos[2]) > 0.01
        if (moved) {
          world.threat = [...s.threatPos] as Vec3
          world.threatUntil = world.time + 3.2
        }
      }
      if (world.threat && world.time >= world.threatUntil) {
        world.threat = null
        if (s.threatActive) {
          useSimStore.setState({ threatActive: false, threatPos: null })
        }
      }
    }

    acc.current += Math.min(rawDt, 0.05)
    if (acc.current < TICK_DT || workerLiveRef.tickInFlight) return
    const dt = Math.min(acc.current, 3 * TICK_DT)
    if (challengeActive && challengeRef.current) {
      challengeRef.current.run.preTick(challengeRef.current.elapsed)
    }
    const sensory = senseWorld(world)
    let channels = channelsFromSensory(sensory)
    // Second fly (social): companion world shares obstacles/foods/
    // threat; each fly senses the other through modelled
    // conspecific geometry (sim/social.ts, labelled). Companion
    // brain ticks every COMPANION_TICK_EVERY primary ticks.
    let companionChannels: Record<string, number> | null = null
    let companionSensory: WorldSensory | null = null
    let socialDistanceM: number | null = null
    let socialSide = 0
    const socialOn = s.socialEnabled && !s.socialShed && !challengeActive
    if (socialOn) {
      if (!companionWorldRef.current) {
        companionWorldRef.current = createWorld(
          s.obstacles, s.foods,
          [world.pos[0] + 2.5, world.pos[1] + 0.2, world.pos[2] - 1.5],
          world.heading - 0.7)
        companionGuardRef.current.reset()
      }
      const cw = companionWorldRef.current
      cw.obstacles = world.obstacles
      cw.foods = world.foods
      cw.threat = world.threat
      cw.threatUntil = world.threatUntil
      cw.lightOn = world.lightOn
      const stimForPrimary = socialStimulus(
        world.pos, world.heading, world.vel, cw.pos, cw.vel)
      channels = mergeSocialChannels(channels, stimForPrimary)
      socialDistanceM = stimForPrimary.distanceM
      socialSide = stimForPrimary.side
      if (seq.current % COMPANION_TICK_EVERY === 0) {
        companionSensory = senseWorld(cw)
        const stimForCompanion = socialStimulus(
          cw.pos, cw.heading, cw.vel, world.pos, world.vel)
        companionChannels = mergeSocialChannels(
          channelsFromSensory(companionSensory), stimForCompanion)
      }
    } else if (!s.socialEnabled) {
      companionWorldRef.current = null
    }
    const silencedKey = Object.entries(s.silencedNeurons)
      .filter(([, v]) => v).map(([k]) => k).sort().join(',')
    if (silencedCache.current.key !== silencedKey) {
      silencedCache.current = {
        key: silencedKey,
        ids: silencedKey
          ? silencedKey.split(',').flatMap(id => resolveNeuronIds(id))
          : [],
      }
    }
    pendingRef.current = {
      sensory, channels, dt, companionSensory,
      companionDt: dt * COMPANION_TICK_EVERY,
      socialDistanceM, socialSide,
    }
    const sent = sendWorkerTick({
      seq: ++seq.current, channels,
      pure: s.pureConnectome, gfCut: s.gfCut,
      silencedIds: silencedCache.current.ids,
      shuffleSeed: s.shuffleSeed,
      resetBrain: localDriverFlags.resetBrain,
      companionChannels,
    })
    if (sent) {
      acc.current = 0
      localDriverFlags.resetBrain = false
    } else {
      pendingRef.current = null
    }
  }

  function reflexFrame(
    s: ReturnType<typeof useSimStore.getState>, rawDt: number,
  ): void {
    // A client challenge needs the worker connectome; if the user
    // explicitly switched to reflex mid-challenge, cancel honestly
    // instead of scoring reflex steering as connectome.
    if (s.clientChallenge?.phase === 'running' &&
        s.engineSelection === 'reflex') {
      s.setClientChallenge(null)
      challengeRef.current = null
      s.logEvent('challenge cancelled — engine switched to reflex')
    }
    const localMode: LocalControlMode =
      s.controlMode === 'evolved_mlp' ? 'evolved_mlp'
      : s.controlMode === 'reflex_baseline' ? 'reflex_baseline'
      : 'hybrid'
    const speedMul = trainingRef.enabled ? trainingRef.speed : 1
    let simDt = Math.min(rawDt, 0.05) * speedMul
    const step = 1 / 60
    let guard = 0
    while (simDt > 0 && guard++ < 40) {
      const dt = Math.min(step, simDt)
      simDt -= dt
      const st = simRef.sim
      const threatActive = st.time < simRef.threatUntil
      if (threatActive) {
        simRef.threatFrom = swoopThreat(
          simRef.threatFrom, simRef.threatPos, dt)
      } else if (s.threatActive && s.engineSource === 'reflex') {
        useSimStore.setState({ threatActive: false, threatPos: null })
      }
      const env: Env = {
        obstacles: s.obstacles, foods: s.foods,
        threat: threatActive ? simRef.threatFrom : null,
        lightOn: s.lightOn,
      }
      stepSim(st, env, simRef.genome, dt, localMode)
      simRef.episodeTime += dt
      trainingRef.reward = st.reward
      if (trainingRef.enabled && !evolutionInFlight() &&
          (simRef.episodeTime >= EPISODE_SECONDS ||
           (st.landed && st.time >= st.feedUntil - 2.9))) {
        simRef.episodeTime = 0
        void evolveAsync(simRef.population, env, simRef.generationSeed++)
          .then(result => {
            simRef.population = result.population
            simRef.genome = result.best
            trainingRef.generation += 1
            trainingRef.episode += 1
            trainingRef.bestFitness = result.bestFitness
            trainingRef.meanFitness = result.meanFitness
            trainingRef.successRate = result.successRate
            trainingRef.history =
              [...trainingRef.history, result.bestFitness].slice(-40)
            simRef.sim = createSim(
              500 + trainingRef.episode * 13,
              [(Math.random() - 0.5) * 8, 1.7, 5.5])
            trainingRef.reward = 0
          })
      }
    }
    acc.current += rawDt
    if (acc.current >= 0.1) {
      acc.current = 0
      tick.current += 1
      const st = simRef.sim, sen = st.sensory
      const side = sen.vision_left > sen.vision_right ? 'left' : 'right'
      const prompt =
        st.state === 'EVADING'
          ? `Looming threat closing (${sen.looming.toFixed(2)})`
          : st.state === 'AVOIDING'
            ? `Obstacle ${side}, proximity ${Math.max(
                sen.vision_left, sen.vision_center,
                sen.vision_right).toFixed(2)}`
            : st.state === 'FORAGING'
              ? `Odor L ${sen.odor_left.toFixed(2)} / R ` +
                `${sen.odor_right.toFixed(2)} — casting upwind`
              : st.state === 'LANDED' ? 'On food source, feeding'
              : 'Meadow nominal; cruising with saccades'
      const payload: TickPayload = {
        tick: tick.current,
        fly: {
          pos: [...st.pos] as Vec3, vel: [...st.vel] as Vec3,
          rot: [st.pitch, st.heading, st.roll],
          wing_speed: st.wing_speed,
        },
        sensory: sen, motor: st.motor, state: st.state,
        llm: {
          status: 'offline', prompt_summary: prompt,
          sensory_injection: {
            vision_left: +sen.vision_left.toFixed(2),
            vision_center: +sen.vision_center.toFixed(2),
            vision_right: +sen.vision_right.toFixed(2),
            looming: +sen.looming.toFixed(2),
            odor_left: +sen.odor_left.toFixed(2),
            odor_right: +sen.odor_right.toFixed(2),
          },
          interpreted_intent: '', active_neurons: [], reasoning: '',
          latency_ms: 0, provenance: 'none',
        },
        training: { ...trainingRef },
        mode: s.controlMode,
      }
      s.setTelemetry(payload, 'local')
    }
  }

  return null
}
