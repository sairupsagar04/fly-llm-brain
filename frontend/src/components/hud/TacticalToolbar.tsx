import {
  useSimStore, type CameraMode, type PlacementMode, type SourceMode,
} from '../../store/useSimStore'
import { Button, Segmented } from '../../ui/primitives'

/**
 * Bottom-centre tactical strip: every world mutation + view control
 * in one compact HUD bar. Mutations mirror to the backend over the
 * bidirectional WebSocket via the store (place_food, place_obstacle,
 * spawn_threat, set_light, pause, reset); placement modes arm a
 * terrain click. No SaaS chrome — chamfered plates, mono labels.
 */
export default function TacticalToolbar() {
  const paused = useSimStore(s => s.paused)
  const cameraMode = useSimStore(s => s.cameraMode)
  const lightOn = useSimStore(s => s.lightOn)
  const placement = useSimStore(s => s.placement)
  const source = useSimStore(s => s.source)
  const showRays = useSimStore(s => s.showRays)
  const showDevMeter = useSimStore(s => s.showDevMeter)
  const socialEnabled = useSimStore(s => s.socialEnabled)
  const engineSource = useSimStore(s => s.engineSource)
  const training = useSimStore(s => s.training)
  const counts = useSimStore(s => s.counts)
  const {
    addObstacle, removeObstacle, triggerThreat, dropFood, togglePause,
    resetFly, setCamera, toggleLight, setPlacement, setSource,
    toggleRays, toggleDevMeter, setTraining, clearObjects, toggleSocial,
  } = useSimStore.getState()

  const placeBtn = (mode: PlacementMode, label: string) => (
    <Button key={mode} active={placement === mode}
      onClick={() => setPlacement(placement === mode ? 'none' : mode)}>
      {label}
    </Button>
  )
  const speedValue = training.enabled ? String(training.speed) : 'live'

  return (
    <div className="tactical-strip" aria-label="Tactical controls">
      <div className="strip-group">
        <span className="strip-label">PLACE</span>
        {placeBtn('food', 'Food')}
        {placeBtn('bitter', 'Bitter')}
        {placeBtn('obstacle', 'Obstacle')}
        {placeBtn('threat', 'Threat')}
        <span className="strip-counts" aria-label={`${counts.foods} foods, ${counts.obstacles} obstacles`}>
          F {counts.foods} · O {counts.obstacles}
        </span>
        <Button variant="danger" onClick={clearObjects}
          disabled={counts.foods === 0 && counts.obstacles === 0}>
          Clear
        </Button>
      </div>
      <div className="strip-group">
        <span className="strip-label">ACT</span>
        <Button variant="danger" onClick={() => triggerThreat()}>Looming</Button>
        <Button onClick={dropFood}>Drop food</Button>
        <Button onClick={addObstacle}>+Obs</Button>
        <Button onClick={removeObstacle}>−Obs</Button>
      </div>
      <div className="strip-group">
        <span className="strip-label">CAM</span>
        <Segmented label="Camera mode" value={cameraMode} onChange={setCamera}
          options={[['chase', 'Chase'], ['orbit', 'Orbit'], ['pov', 'Fly-Eye']] as
            readonly (readonly [CameraMode, string])[]} />
      </div>
      <div className="strip-group">
        <span className="strip-label">SIM</span>
        <Segmented label="Simulation speed" value={speedValue}
          options={[['live', 'Live'], ['1', '1x'], ['5', '5x'], ['20', '20x']] as const}
          onChange={v => v === 'live'
            ? setTraining({ enabled: false })
            : setTraining({ enabled: true, speed: Number(v) as 1 | 5 | 20 })} />
        <Button onClick={togglePause}>{paused ? 'Resume' : 'Pause'}</Button>
        <Button onClick={resetFly}>Reset</Button>
      </div>
      <div className="strip-group">
        <span className="strip-label">ENV</span>
        <Button active={lightOn} onClick={toggleLight} aria-pressed={lightOn}>
          {lightOn ? 'Sun on' : 'Sun low'}
        </Button>
        <Button active={showRays} onClick={toggleRays} aria-pressed={showRays}>
          Sightlines
        </Button>
        <Button active={showDevMeter} onClick={toggleDevMeter} aria-pressed={showDevMeter}>
          FPS
        </Button>
        <Button active={socialEnabled} onClick={toggleSocial}
          aria-pressed={socialEnabled}
          disabled={engineSource !== 'worker'}
          title={engineSource === 'worker'
            ? 'Second fly, same MaleCNS worker graph; modelled conspecific sensing (labelled), half tick rate'
            : 'Second fly needs the browser connectome worker engine'}>
          Social
        </Button>
      </div>
      <div className="strip-group">
        <span className="strip-label">LINK</span>
        <Segmented label="Backend source" value={source} onChange={setSource}
          options={[['auto', 'Auto'], ['live', 'Live Backend'], ['mock', 'Browser Fallback']] as
            readonly (readonly [SourceMode, string])[]} />
      </div>
    </div>
  )
}
