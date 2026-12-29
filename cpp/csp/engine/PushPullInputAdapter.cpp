#include <csp/engine/PushPullInputAdapter.h>

namespace csp
{
PushPullInputAdapter::PushPullInputAdapter( Engine *engine, CspTypePtr &type, PushMode pushMode,
                                            PushGroup *group, bool adjustOutOfOrderTime )
            : PushInputAdapter(engine, type, pushMode, group),
              m_stream(nullptr),
              m_nextPullEvent(nullptr),
              m_tailEvent(nullptr),
              m_notifiedEndOfPull(false),
              m_adjustOutOfOrderTime(adjustOutOfOrderTime),
              m_streamEnabled(false)
{
}

PushPullInputAdapter::~PushPullInputAdapter()
{
}

void PushPullInputAdapter::start( DateTime start, DateTime end )
{
    //adapters fed by a stream get all of their replay data through the stream
    if( m_streamEnabled )
        return;

    auto * nextEvent = nextPullEvent();
    if( nextEvent )
        scheduleNextPullEvent( nextEvent );
}

void PushPullInputAdapter::stop()
{
    if( m_streamEnabled )
        return;

    rootEngine() -> cancelCallback( m_timerHandle );

    //free up any unused events
    PushPullEvent * event = nextPullEvent();
    while( event )
    {
        delete event;
        event = nextPullEvent();
    }
}

void PushPullInputAdapter::scheduleNextPullEvent( PushPullEvent * nextEvent )
{
    //Note that we make nextEvent mutable in the lambda since we need to be able to update it in processNextPullEvent
    //which can return false to force a rescheduled re-attempt with a new event pointer
    m_timerHandle = rootEngine() -> scheduleCallback( nextEvent -> time,
                                                      [this, nextEvent]() mutable
                                                      {
                                                          return processNextPullEvent( nextEvent ) ? nullptr : this;
                                                      } );
}

bool PushPullInputAdapter::processNextPullEvent( PushPullEvent *& nextEvent )
{
    [[maybe_unused]] bool consumed = consumePullEvent( nextEvent );
    assert( consumed );

    while( ( nextEvent = nextPullEvent() ) &&
           nextEvent -> time == rootEngine() -> now() )
    {
        if( !consumePullEvent( nextEvent ) )
            return false;
    }

    if( nextEvent )
        scheduleNextPullEvent( nextEvent );

    return true;
}

void PushPullInputAdapter::setStream( PushPullStream * stream )
{
    m_stream = stream;
    m_streamEnabled = true;
}

void PushPullInputAdapter::enableStream()
{
    if( started() )
        CSP_THROW( RuntimeException, "PushPullInputAdapter::enableStream must be called before the adapter is started" );

    m_streamEnabled = true;
}

bool PushPullInputAdapter::consumePullEvent( PushPullEvent * event )
{
    return switchCspType( dataType(),
                          [ this, event ]( auto tag )
                          {
                              using T = typename decltype(tag)::type;
                              TypedPushPullEvent<T> *tevent = static_cast<TypedPushPullEvent<T> *>( event );

                              bool consumed = consumeTick( tevent -> data );
                              if( consumed )
                                  delete tevent;
                              return consumed;
                          } );
}

void PushPullInputAdapter::deletePullEvent( PushPullEvent * event )
{
    switchCspType( dataType(),
                   [ event ]( auto tag )
                   {
                       using T = typename decltype(tag)::type;
                       delete static_cast<TypedPushPullEvent<T> *>( event );
                   } );
}

PushPullEvent * PushPullInputAdapter::nextPullEvent()
{
    while( m_nextPullEvent == nullptr )
    {
        //Any PushPullInputAdapter instance can update events on any other adapter
        PushPullEvent * event = rootEngine() -> pushPullEventQueue().popAll();
        while( event )
        {
            PushPullEvent * next = event -> next;
            event -> adapter -> setNextPushPullEvent( event );
            event = next;
        }
    }

    //DateTime of None is the sentinel value for replay complete
    if( m_nextPullEvent -> time.isNone() )
        return nullptr;
    
    auto * event = m_nextPullEvent;
    m_nextPullEvent = m_nextPullEvent -> next;

    //Always force time before start to start.  There are two possibilities:
    //- User asked to replay from EARLIEST, so they should get all ticks replayed and we cant replay before starttime
    //- User asked to replay from STARTTIME in which case, if the adapter is written correctly, we shouldnt get ticks before starttime
    if( event -> time < rootEngine() -> startTime() ) [[unlikely]]
        event -> time = rootEngine() -> startTime();
    
    if( m_adjustOutOfOrderTime )
        event -> time = std::max( event -> time, rootEngine() -> now() );

    return event;    
}

}
