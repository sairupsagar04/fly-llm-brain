import { describe,it,expect } from 'vitest'
import { computeSensoryMotor } from './useSimStore'
describe('mock connectome',()=>{
  it('looming threat left -> escape + turn right',()=>{
    const r=computeSensoryMotor([0,1.2,0],0,[],[-1,1.4,-1.5],null,true)
    expect(r.state).toBe('ESCAPING'); expect(r.motor.escape).toBeGreaterThan(0.4)
    expect(r.motor.right_turn).toBeGreaterThan(r.motor.left_turn)
  })
  it('food odor -> approaching, thrust up',()=>{
    const r=computeSensoryMotor([0,1,0],0,[],null,[0.5,0.8,-1],true)
    expect(r.state).toBe('APPROACHING'); expect(r.sensory.odor).toBeGreaterThan(0.35)
  })
  it('empty arena cruises, no escape',()=>{
    const r=computeSensoryMotor([0,1.2,0],0,[],null,null,true)
    expect(r.state).toBe('CRUISING'); expect(r.motor.escape).toBe(0)
  })
  it('obstacle right -> turn left (crossed pathway)',()=>{
    const r=computeSensoryMotor([0,1.2,0],0,[{id:9,pos:[0.8,1,-1.2],size:[0.7,2,0.7],kind:'box'}],null,null,true)
    expect(r.sensory.vision_right).toBeGreaterThan(0.2)
    expect(r.motor.left_turn).toBeGreaterThan(r.motor.right_turn)
  })
})
