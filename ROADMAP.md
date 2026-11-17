# Roadmap: research questions

These are open questions, not plans. This file deliberately contains no methods and no implementation details.

## 0. Registering uncoordinated cameras into one consistent frame

How can captures from independent, uncoordinated devices be registered into one consistent frame, when the baselines are wide, the views overlap little, and the clock offsets between devices are unknown?

- When does a set of such captures contain enough shared structure to be registered at all, and how can that be known before reconstructing?
- How should registration failures be reported (which devices, which time spans) so that they can be acted on?

## a. From a reconstruction to a scene a physics engine can step

How do we get from a multi-view reconstruction to a scene that a physics engine can simulate?

- Which parts of the scene are separate bodies, and which of those are articulated (doors, drawers, lids, tools)? What are their joints and limits?
- What physical parameters (mass, friction, stiffness) can be inferred from observation, and how uncertain are they?
- What collision geometry is faithful enough for contact-rich interaction while staying cheap enough to step?

## b. Learning rewards and task progress from expert demonstrations

How can a reward, or a measure of task progress, be learned from recordings of skilled people doing the task?

- What separates progress from incidental motion in a demonstration?
- How well does such a signal transfer across people, environments and embodiments?

## c. Measuring sim2real transfer and localizing failures

How should transfer from a reconstructed simulation to the real setting be measured?

- When a policy fails in the real setting, can the failure be attributed to a specific gap (geometry, physical parameters, appearance, sensing, timing)?
- Which of these gaps can be measured from capture data alone?
