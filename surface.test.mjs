import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {camera, heightAt, shade, validate} from './web/surface.mjs';

const data=JSON.parse(readFileSync(new URL('./web/run.json',import.meta.url),'utf8'));
const {grid,runs}=data;

test('loss lookup preserves the real grid including all four edges',()=>{
  for(const j of [0,1,15,40])for(const i of [0,8,25,40]){
    assert.equal(heightAt(grid,i/40,j/40),grid[j][i]);
  }
  const mean=(grid[4][7]+grid[5][7]+grid[4][8]+grid[5][8])/4;
  assert.ok(Math.abs(heightAt(grid,7.5/40,4.5/40)-mean)<1e-12);
});

test('the projected start and momentum end agree with measured loss within grid resolution',()=>{
  for(const p of [runs[1].history[0],runs[1].history[100]]){
    assert.ok(Math.abs(heightAt(grid,p.x,p.y)-p.loss)<.005);
  }
});

test('both camera modes produce finite positions for every epoch',()=>{
  for(const run of runs)for(const {x,y} of run.history){
    const z=heightAt(grid,x,y);
    assert.deepEqual(camera(0,0,true)(x,y,z),[x,y,y]);
    for(const angle of [0,Math.PI/2,Math.PI]){
      assert.ok(camera(angle,.69,false)(x,y,z).every(Number.isFinite));
    }
  }
  assert.notEqual(shade(0),shade(1));
});

test('the viewer rejects partial or corrupt training data before rendering',()=>{
  assert.doesNotThrow(()=>validate(data));
  assert.throws(()=>validate({...data,grid:grid.slice(1)}));
  const broken=structuredClone(data);
  broken.runs[0].history[42].loss=null;
  assert.throws(()=>validate(broken));
  assert.throws(()=>validate({...data,runs:runs.slice(1)}));
});

test('evaluation reconciles the split, reported accuracy, error list and confusion matrix',()=>{
  for(const damage of [
    d=>d.counts.train=0,
    d=>d.rate=null,
    d=>d.runs[0].test.matrix[1][2]=-1,
    d=>d.runs[0].test.accuracy=1,
    d=>d.runs[0].test.errors[0].actual=0,
    d=>d.runs[1].test.errors=[]
  ]){
    const broken=structuredClone(data);
    damage(broken);
    assert.throws(()=>validate(broken),/Invalid experiment/);
  }
});
