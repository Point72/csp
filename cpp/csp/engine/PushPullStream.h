#pragma once

#include <csp/core/SRMWLockFreeQueue.h>
#include <csp/engine/PushPullEvent.h>
#include <csp/engine/Scheduler.h>
#include <atomic>
#include <condition_variable>
#include <mutex>

namespace csp
{

class InputAdapter;
class PushPullInputAdapter;
class RootEngine;

/*
A PushPullStream represents a single, time ordered source of replay data ( ie a kafka partition ) which can feed one or many
PushPullInputAdapters.  An adapter is fed by at most one stream.

By default PushPullInputAdapters share a single unbounded replay queue on the engine and the engine has to look ahead one event per
adapter.  That queue cant be bounded since a producer could end up blocked pushing to one adapter while the engine is waiting
on the next event of another adapter fed by that same producer.  Since a PushPullStream is time ordered, the engine only needs to look
ahead one event on the stream rather than per adapter, which lets the stream queue be bounded: the engine only waits on a stream
when it is empty, and producers only block when it is full.  

Usage:
  - call adapter -> setStream( &stream ) on every adapter the stream feeds before the engine starts.  If the stream isnt known until
    data arrives ( ie kafka keys ), call adapter -> enableStream() before start instead and setStream( &stream ) from the producer
    thread before the adapter's first replay tick
  - the owner of the stream calls start() / stop() from the engine thread, typically from its adapter or adapter manager start / stop.
    start() should be called once the producer is running since it waits for the first event.  stop() frees any queued events, so
    producers should be stopped first.  Producers blocked on a full stream are released by stop(), so stop the stream before joining them
  - push replay ticks as usual with adapter -> pushTick( false, time, value ), they go to the adapter's stream.  Live ticks are unaffected
  - call flagReplayComplete() once the stream has no more replay data.  Adapters still need to be flagged live as usual
  - data pushed into a stream must be time ordered across all of its adapters.  Out of order times will throw unless the
    event's adapter was created with adjustOutOfOrderTime, in which case they are moved up to engine time
  - in blocking mode pushTick will block the producer while the stream is full, so it must not be called from the engine thread.
    Producers that service multiple streams from a single thread must not block on one stream ( the engine may be waiting on
    another one ), they should use a non-blocking stream and use full() to stop reading from the source until the stream drains
*/
class PushPullStream
{
public:
    PushPullStream( RootEngine * engine, size_t capacity, bool blocking = true );
    virtual ~PushPullStream();

    //called from producer thread
    size_t size() const     { return m_size; }
    size_t capacity() const { return m_capacity; }
    bool   full() const     { return m_size >= m_capacity; }

    //called once all replay events have been pushed
    void flagReplayComplete()   { m_replayComplete = true; }
    bool replayComplete() const { return m_replayComplete; }

    //called from engine thread
    void start();
    void stop();

protected:
    //virtual so that dialects can release their locks ( ie the python GIL ) while waiting
    //called from the engine thread, waits for the next event
    virtual PushPullEvent * nextEvent();
    //called from producer thread in blocking mode, waits while the stream is full
    virtual void waitWhileFull();

private:
    friend class PushPullInputAdapter;

    //called from producer thread, returns false if the stream was stopped and the event wasnt taken
    bool push( PushPullEvent * event );

    const InputAdapter * processNextEvent();
    
    void scheduleNextEvent();
    void eventConsumed();

    using Queue = SRMWLockFreeQueue<PushPullEvent>;

    RootEngine            * m_engine;
    Queue                   m_queue;
    Scheduler::Handle       m_timerHandle;
    PushPullEvent         * m_nextEvent;
    size_t                  m_capacity;
    bool                    m_blocking;

    std::atomic<size_t>     m_size;
    std::atomic<bool>       m_replayComplete;
    std::atomic<bool>       m_stopped;

    //for blocking producers
    std::mutex              m_lock;
    std::condition_variable m_notFull;
};

}
